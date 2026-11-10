import shutil
import torch
import pytest
from liars_poker.training.prefix_storage import save_prefix, load_prefix, collect_unused


def test_lossless_shared_and_portable(tmp_path):
    state=dict(version='packed-prefix-v1',spec={'ranks':6},average=[torch.arange(1000,dtype=torch.float32),torch.zeros(4000)])
    store=tmp_path/'store';a=tmp_path/'a';b=tmp_path/'b'
    save_prefix(a,state,store)
    changed={**state,'average':[state['average'][0]+1,state['average'][1]]}
    save_prefix(b,changed,store)
    assert len(list(store.glob('*.zst')))==3
    for actual,want in zip(load_prefix(a)['average'],state['average']):
        assert torch.equal(actual,want)
    portable=tmp_path/'portable';shutil.copytree(b,portable)
    shutil.rmtree(a);shutil.rmtree(b);shutil.rmtree(store)
    for actual,want in zip(load_prefix(portable)['average'],changed['average']):
        assert torch.equal(actual,want)


def test_corrupt_component_rejected(tmp_path):
    state=dict(version='packed-prefix-v1',spec={},average=[torch.zeros(100)])
    save_prefix(tmp_path,state)
    component=next((tmp_path/'prefix_components').glob('*.zst'))
    component.write_bytes(b'broken')
    with pytest.raises(Exception):load_prefix(tmp_path)


def test_legacy_and_failure_keep_previous_publication(tmp_path,monkeypatch):
    state=dict(version='packed-prefix-v1',spec={},average=[torch.arange(20,dtype=torch.float32)])
    torch.save(state,tmp_path/'hybrid_prefix.pt')
    assert torch.equal(load_prefix(tmp_path)['average'][0],state['average'][0])
    from liars_poker.training import prefix_storage
    def fail(*a,**kw):raise IOError('verification failed')
    monkeypatch.setattr(prefix_storage,'_read_component',fail)
    with pytest.raises(IOError):save_prefix(tmp_path,state)
    assert torch.equal(load_prefix(tmp_path)['average'][0],state['average'][0])


def test_migration_preserves_existing_score_identity(tmp_path):
    from scripts.showdown_retention import convert_prefix
    from liars_poker.eval.neural_snapshot_queue import fingerprint
    policy=tmp_path/'policy';policy.mkdir()
    state=dict(version='packed-prefix-v1',spec={},average=[torch.arange(50,dtype=torch.float32)])
    torch.save(state,policy/'hybrid_prefix.pt')
    before=fingerprint(policy)
    convert_prefix(policy,tmp_path/'store')
    assert fingerprint(policy)==before
    save_prefix(policy,{**state,'average':[state['average'][0]+1]})
    assert fingerprint(policy)!=before
