"""Commitment, guard handoff, serialization, and all five recipe gates."""
from types import SimpleNamespace
import pytest
import torch
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import Solution, PolicyBlock, retain_growth_state, transfer_growth
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine, FastExplicitChoiceSearch
from scripts.pbs_sog_committed import CommittedPlan, CommittedPolicy, export_engine, save_plan, load_plan
from scripts.pbs_sog_committed import MemoryChoiceEngine
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.run_pbs_five_search import SPECS, transfer_fast, checkpoint_save, checkpoint_load, restore_checkpoint


def game(device='cpu'):
    d,t,x,y=toy(device)
    t=t.repeat(1,1,3)[:,:,:8].contiguous()
    net=ChoiceMatrixValue(d,t)
    net.correction.normal_(std=.4)
    net.prepare()
    return d,t,x,y,net


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
def test_compact_export_preserves_rows_and_all_handoff_bounds(tmp_path,actor):
    d,t,x,y,net=game()
    tr=GSGTree(8,-1,actor,'cpu',4)
    e=FastExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    e.configure(x,y);e.advance(64)
    q=Solution(e,0,None);q.metrics={'updates':64}
    reference=CommittedPlan.from_solution(q)
    original=[PolicyBlock(q,s) for s in (0,1)]
    del q
    actual=export_engine(e,0,{'updates':64})
    for name in ('p','own','bounds'):
        for a,b in zip(getattr(actual,name),getattr(reference,name)):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
    ident={'actor':actor}
    save_plan(tmp_path/'plan',actual,ident)
    restored=load_plan(tmp_path/'plan',ident)
    for seat in (0,1):
        for h in actual.summary_index[seat]:
            a=actual.block(seat).summary(h,'cpu')
            b=original[seat].summary(h,'cpu')
            torch.testing.assert_close(a.own,b.own,rtol=0,atol=0)
            torch.testing.assert_close(a.opponent_value,b.opponent_value,rtol=0,atol=0)
        for h in actual.index:
            if actual.covers(h,seat):
                torch.testing.assert_close(restored.block(seat).rows(h),reference.block(seat).rows(h),rtol=0,atol=0)
    with pytest.raises(ValueError,match='different frozen'):
        load_plan(tmp_path/'plan',{'actor':3})


@torch.no_grad()
def test_fast_transfer_matches_original():
    d,t,x,y,net=game()
    old=FastExplicitChoiceEngine(GSGTree(8,-1,0,'cpu',2),d,t,net=net,graph=False)
    old.configure(x,y);old.advance(16)
    state=retain_growth_state(old)
    engines=[]
    for transfer in (transfer_growth,transfer_fast):
        e=FastExplicitChoiceEngine(GSGTree(8,-1,0,'cpu',2,[3]),d,t,net=net,graph=False)
        e.configure(x,y);transfer(state,e);engines.append(e)
    for a,b in zip((*engines[0].p,*engines[0].reg),(*engines[1].p,*engines[1].reg)):
        torch.testing.assert_close(a,b,rtol=0,atol=0)


@torch.no_grad()
@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('protected',[None,0,1])
def test_memory_engine_numerical_parity(device,protected):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y,net=game(device)
    tr=GSGTree(8,-1,0,device,4)
    engines=[]
    for cls in (FastExplicitChoiceEngine,MemoryChoiceEngine):
        e=cls(tr,d,t,net=net,graph=device=='cuda',protected=protected)
        if isinstance(e,MemoryChoiceEngine):e.frontier_chunk=7  # exercise multiple partial chunks
        optout=x.new_full(x.shape,.1) if protected is not None else None
        e.compile(x,y,optout);e.advance(64);e.close();engines.append(e)
    for a,b in zip((*engines[0].p,*engines[0].sums,engines[0].choice_sum),
                   (*engines[1].p,*engines[1].sums,engines[1].choice_sum)):
        # CUDA reductions may differ by a few rounding units when buffer
        # lifetimes change. Permit numerical noise, not material policy drift.
        rtol,atol=(1e-6,1e-7) if a.dtype==torch.float32 else (1e-12,1e-12)
        torch.testing.assert_close(a,b,rtol=rtol,atol=atol)


@torch.no_grad()
def test_opening_commitment_and_guarded_frontier():
    d,t,x,y,net=game()
    e=FastExplicitChoiceEngine(GSGTree(8,-1,0,'cpu',4),d,t,net=net,graph=False)
    e.configure(x,y);e.advance(32)
    q=Solution(e,0,None);q.metrics={'updates':32,'seconds':0}
    plan=CommittedPlan.from_solution(q)
    for seat,covered,missing in ((0,[0,3],15),(1,[1,7],31)):
        search=FastExplicitChoiceSearch(d,t,net,updates=16,passes=0,terminal_cutoff=0,graph=False)
        policy=CommittedPolicy(search,seat,plan.block(seat))
        for h in covered:
            torch.testing.assert_close(policy.tensor_probabilities([h],seat)[0],plan.block(seat).rows(h),rtol=0,atol=0)
        assert policy.solves==0
        p=policy.tensor_probabilities([missing],seat)
        assert policy.solves==1 and torch.isfinite(p).all()
        torch.testing.assert_close(p.sum(-1),torch.ones_like(p.sum(-1)))
        anchor=missing^(1<<(missing.bit_length()-1))
        assert policy.blocks[anchor].history==anchor
        policy.tensor_probabilities([missing],seat)
        assert policy.solves==1


@torch.no_grad()
def test_memory_engine_eager_matches_cuda_graph():
    if not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y,net=game('cuda')
    tr=GSGTree(8,-1,0,'cuda',4)
    results=[]
    for graph in (True,False):
        e=MemoryChoiceEngine(tr,d,t,net=net,graph=graph)
        e.frontier_chunk=7
        e.compile(x,y);e.advance(64);e.close()
        results.append([v.clone() for v in (*e.p,*e.sums,e.choice_sum)])
    for a,b in zip(*results):
        torch.testing.assert_close(a,b,rtol=1e-12,atol=1e-12)


@torch.no_grad()
@pytest.mark.parametrize('spec',SPECS,ids=[s['name'] for s in SPECS])
def test_all_five_end_to_end_on_gpu(spec):
    if not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y,net=game('cuda')
    ext=[3] if spec['depth']==2 else []
    e=FastExplicitChoiceEngine(GSGTree(8,-1,0,'cuda',spec['depth'],ext),d,t,net=net,graph=True)
    e.compile(x,y);e.advance(16)
    plan=export_engine(e,0,{'updates':16,'seconds':0})
    for seat in (0,1):
        search=FastExplicitChoiceSearch(d,t,net,updates=16,extra_edges=min(spec['later'],64),passes=2,terminal_cutoff=3)
        policy=CommittedPolicy(search,seat,plan.block(seat))
        attack=StableActualD1(policy)
        # Query all legal first decisions and actual later handoffs; no scoring
        # seed or hand is passed to either defender or attacker construction.
        hh=[0,3,15] if seat==0 else [1,7,31]
        pp=policy.tensor_probabilities(hh,seat)
        torch.testing.assert_close(pp.sum(-1),torch.ones_like(pp.sum(-1)))
        aa=attack.tensor_probabilities([1 if seat==0 else 0],1-seat)
        assert torch.all((aa==0)|(aa==1))
        torch.testing.assert_close(aa.sum(-1),torch.ones_like(aa.sum(-1)))
    e.close()


@torch.no_grad()
def test_construction_checkpoint_resumes_exactly(tmp_path):
    d,t,x,y,net=game()
    tr=GSGTree(8,-1,0,'cpu',2)
    e=FastExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    e.configure(x,y);e.advance(16)
    path=tmp_path/'checkpoint.pt.zst'
    checkpoint_save(path,e,[],0,0,[],{'policy':'test'})
    state=checkpoint_load(path,{'policy':'test'})
    new=FastExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    new.configure(x,y);restore_checkpoint(new,state)
    e.advance(16);new.advance(16)
    for aa,bb in zip((*e.p,*e.sums,e.choice_sum),(*new.p,*new.sums,new.choice_sum)):
        torch.testing.assert_close(aa,bb,rtol=0,atol=0)
    assert checkpoint_load(path,{'policy':'different'}) is None
