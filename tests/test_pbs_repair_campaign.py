import numpy as np
import torch
import pytest
from types import SimpleNamespace
from scripts.run_pbs_repair_campaign import savez,loadz,release_model_workspaces,opening_callback


def test_compressed_prefix_preserves_rng_and_full_width_history(tmp_path):
    rng=np.random.default_rng(20261120);rng.random(7)
    state=dict(history=(1<<68)|(1<<3),rng=rng.bit_generator.state,
               joint=torch.rand(1,4,4,dtype=torch.float64),
               remaining={(1<<68):([0],torch.ones(1,1,4),torch.full((1,1,4),.25))})
    path=tmp_path/'prefix.pt.zst';savez(path,state);result=loadz(path)
    assert result['history']==state['history']
    assert result['rng']==state['rng']
    torch.testing.assert_close(result['joint'],state['joint'],atol=0,rtol=0)
    restored=np.random.default_rng();restored.bit_generator.state=result['rng']
    np.testing.assert_array_equal(restored.random(10),rng.random(10))
    assert not path.with_suffix('.zst.tmp').exists()


@pytest.mark.parametrize('device',['cpu','cuda'])
@torch.no_grad()
def test_releasing_attacker_workspace_preserves_query_results(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    from scripts.pbs55_runtime import game55
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_ragged_reply import RaggedReplyEngine
    d,t,c=game55(device)
    net=HalfCallValue(d,t,c,width=16).to(device).eval();net.zero_residual=True
    x=torch.full((2,len(d)),1/len(d),device=device)
    y=x.roll(1,1).clone();lasts=[62,64]
    suffix=SimpleNamespace(d=d,engines={})
    attack=SimpleNamespace(population=SimpleNamespace(suffix=suffix,probs={17:x.clone()}))
    suffix.engines[7]=RaggedReplyEngine(d,t,net,lasts,graph=device=='cuda')
    expected=suffix.engines[7].root_means(x,y,[16])[16].clone()
    cached=attack.population.probs[17]
    release_model_workspaces([attack,attack])
    assert not suffix.engines and attack.population.probs[17] is cached
    suffix.engines[7]=RaggedReplyEngine(d,t,net,lasts,graph=device=='cuda')
    actual=suffix.engines[7].root_means(x,y,[16])[16]
    torch.testing.assert_close(actual,expected,atol=0,rtol=0)
    release_model_workspaces([attack])


@pytest.mark.parametrize('fail',[False,True])
def test_opening_observer_releases_lazily_created_query_workspaces(fail):
    suffix=SimpleNamespace(d=torch.ones(1),engines={})
    population=SimpleNamespace(suffix=suffix,probs={})
    attack=SimpleNamespace(population=population)
    def consume(it,jobs,p,b):
        suffix.engines[1]=object();population.probs[123]='saved policy row'
        if fail:raise ValueError('callback failure')
        return (it,jobs,p,b)
    callback=opening_callback(consume,[attack,attack])
    if fail:
        with pytest.raises(ValueError,match='callback failure'):callback(1,2,3,4)
    else:assert callback(1,2,3,4)==(1,2,3,4)
    assert suffix.engines=={} and population.probs[123]=='saved policy row'


def test_checkpoint_staging_uses_selected_scratch_and_preserves_tensors(tmp_path,monkeypatch):
    import tempfile
    from scripts import run_pbs_repair_campaign as campaign
    selected=[];original=tempfile.SpooledTemporaryFile
    def spool(*args,**kwargs):
        selected.append(kwargs['dir']);kwargs['max_size']=1
        return original(*args,**kwargs)
    monkeypatch.setattr(campaign,'checkpoint_scratch_directory',lambda:str(tmp_path))
    monkeypatch.setattr(tempfile,'SpooledTemporaryFile',spool)
    expected={'reg':torch.arange(32,dtype=torch.float64)}
    path=tmp_path/'solver.pt.zst';savez(path,expected)
    actual=loadz(path)
    torch.testing.assert_close(actual['reg'],expected['reg'],atol=0,rtol=0)
    assert selected==[str(tmp_path)]
    assert list(tmp_path.iterdir())==[path], 'Temporary staging file leaked'
