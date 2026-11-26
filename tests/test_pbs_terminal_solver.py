import torch
from scripts.pbs18_core import game18
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_terminal_solver import TerminalEngine
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_fixed_seat import SeatValue


@torch.no_grad()
def test_terminal_backups_and_average_match_reference():
    torch.set_num_threads(1);torch.manual_seed(234)
    d,t,c=game18();d=d.double();t=t.double();c=c.double()
    net=SeatValue(d,t,c,width=16).double().eval()
    x=torch.rand(2,len(d),dtype=d.dtype);y=torch.rand_like(x)
    x[0,:3]=0;y[1,2:5]=0;x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    for actor in (0,1):
        tree=SharedMassTree(d,t,13,actor,depth=None,shared_calls=True)
        tree.uniform=(1/tree.degrees.double()[tree.parent])[None,:,None].expand(1,-1,len(d))
        engine=TerminalEngine(tree,2,graph=False)
        reference=BroadAvgEngine(tree,net,2,graph=False,stable_numerics=True)
        engine.reset(x,y);reference.reset(x,y)
        p=tree.normalize_strategy(torch.rand_like(engine.p))
        r=tree.reaches(p,x,y)
        for s in (0,1):
            av,aq=engine.backup(p,r[1-s],s)
            bv,bq=reference.backup_seat(p,r,s,None)
            torch.testing.assert_close(av,bv,rtol=1e-12,atol=1e-15)
            torch.testing.assert_close(aq,bq,rtol=1e-12,atol=1e-15)
        for _ in range(32):engine.step();reference.step()
        torch.testing.assert_close(engine.p,reference.p,atol=1e-9,rtol=1e-9)
        torch.testing.assert_close(tree.normalize_strategy(engine.sums),tree.normalize_strategy(reference.sums[0]),atol=1e-9,rtol=1e-9)
        result=engine.run(x,y,512)
        assert bool(torch.isfinite(result['gap_percent']).all())
        assert float(result['gap_percent'].max())<1.
        for values in result['values']:assert float(values.abs().max())<1.0000001


def test_rejects_neural_frontier():
    import pytest
    d,t,_=game18();tree=SharedMassTree(d,t,8,0,depth=2,shared_calls=True)
    with pytest.raises(ValueError,match='complete terminal'):TerminalEngine(tree)


def test_rejects_invalid_beliefs():
    import pytest
    d,t,_=game18();tree=SharedMassTree(d,t,15,0,depth=None,shared_calls=True)
    engine=TerminalEngine(tree,1,graph=False);x=torch.ones(1,len(d));y=x.clone()
    with pytest.raises(ValueError,match='Impossible'):engine.run(x*0,y,1)
    for invalid in (float('nan'),float('inf'),-1.):
        bad=x.clone();bad[0,0]=invalid
        with pytest.raises(ValueError,match='finite and nonnegative'):engine.run(bad,y,1)


def test_full_precision_scope_restores_caller_even_on_failure():
    from scripts.pbs_terminal_solver import full_precision_matmul
    import pytest
    previous=torch.get_float32_matmul_precision()
    @full_precision_matmul
    def check(fail=False):
        assert torch.get_float32_matmul_precision()=='highest'
        if fail:raise RuntimeError('test failure')
    try:
        torch.set_float32_matmul_precision('high');check()
        assert torch.get_float32_matmul_precision()=='high'
        with pytest.raises(RuntimeError,match='test failure'):check(True)
        assert torch.get_float32_matmul_precision()=='high'
    finally:torch.set_float32_matmul_precision(previous)
