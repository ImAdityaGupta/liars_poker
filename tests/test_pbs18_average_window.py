import pytest
import torch
from scripts.pbs18_persistent import engine, ExactCompletion, save_checkpoint, load_checkpoint
from scripts.run_pbs18_average_continuation import WindowEngine, WindowView
from tests.test_pbs18_persistent import fixture


@torch.no_grad()
def test_window_matches_explicit_average_and_does_not_change_training(tmp_path):
    d,t,net,_=fixture();e=engine(d,t,net,[3,15]);e.advance(19)
    path=tmp_path/'start.pt';save_checkpoint(path,e,[3,15])
    observer,_=load_checkpoint(path,engine_type=WindowEngine);observer.start_window()
    exact=ExactCompletion(d,t);total=torch.zeros_like(exact.tree.uniform)
    for iteration in range(1,24):
        p=exact.policy(observer,average=False);r=exact.tree.reaches(p,*observer.ones)
        own=torch.where(exact.tree.actors[exact.tree.parent][None,:,None]==0,
                        r[0][:,exact.tree.parent],r[1][:,exact.tree.parent])
        total+=iteration*own*p
        e.advance(1);observer.advance(1)
    actual=exact.policy(WindowView(observer));expected=exact.tree.normalize_strategy(total)
    # At zero own reach the behavioral fallback is arbitrary: a zero-mass
    # virtual CALL/M row and a zero-mass real-action row use different defaults.
    # Compare complete realization plans, which uniquely define the mixture.
    ra=exact.tree.reaches(actual,*observer.ones);rb=exact.tree.reaches(expected,*observer.ones)
    for seat in (0,1):
        ids=exact.tree.actors[exact.tree.parent]==seat;parents=exact.tree.parent[ids]
        torch.testing.assert_close(ra[seat][:,parents]*actual[:,ids],rb[seat][:,parents]*expected[:,ids])
    za=exact.tree.evaluate(actual,*observer.base);zb=exact.tree.evaluate(expected,*observer.base)
    torch.testing.assert_close(za['gap_percent'],zb['gap_percent'])
    for key in ('p','reg','sums','frontier_sum'):
        for x,y in zip(getattr(e,key),getattr(observer,key)):torch.testing.assert_close(x,y,rtol=0,atol=0)
    torch.testing.assert_close(e.choice_sum,observer.choice_sum,rtol=0,atol=0)
    e.close();observer.close()


@torch.no_grad()
def test_window_cuda_graph_matches_eager():
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    d,t,net,_=fixture('cuda',torch.float32)
    a=engine(d,t,net,[3,15],engine_type=WindowEngine)
    b=engine(d,t,net,[3,15],engine_type=WindowEngine,graph=True)
    for e in (a,b):e.advance(19);e.start_window();e.advance(37)
    for x,y in zip(a.window_sums+[a.window_choice],b.window_sums+[b.window_choice]):
        torch.testing.assert_close(x,y,rtol=1e-4,atol=3e-5)
    a.close();b.close()
