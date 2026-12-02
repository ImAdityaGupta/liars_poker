"""Gadget endpoint reductions, reach weighting, export and CUDA parity."""
import pytest
import torch
from tests.test_pbs_five_search import game
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_regularized_gadget import RegularizedEngine,RegularizedBlock,reference_at
from scripts.pbs_sog_committed import CommittedPlan
from scripts.pbs_sog import Solution

torch.set_num_threads(1)

def make(device,actor,protected,alpha,graph=False):
    torch.manual_seed(47)
    d,t,x,y,net=game(device)
    if device=='cuda':d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    tree=GSGTree(8,-1,actor,device,2,[3])
    u=torch.full_like(x,1/x.shape[-1]);r=(x if protected==1 else y).clone()
    r[:,0]=0;r/=r.sum(-1,keepdim=True)
    roots=[x,y];roots[1-protected]=u
    e=RegularizedEngine(tree,d,t,net=net,protected=protected,reference=r,alpha=alpha,graph=graph)
    e.compile(*roots,x.new_full(x.shape,.1))
    return e,roots,r,net

@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('protected',[0,1])
@pytest.mark.parametrize('alpha',[0.,1.])
@torch.no_grad()
def test_endpoint_reduces_to_original_game(actor,protected,alpha):
    e,roots,r,net=make('cpu',actor,protected,alpha)
    original=LargeChoiceEngine(e.tree,e.d,e.truth,net=net,
                              protected=protected if alpha==1 else None,graph=False)
    refroots=list(roots)
    if alpha==0:refroots[1-protected]=r
    original.compile(*refroots,e.optout if alpha==1 else None)
    for _ in range(32):e.advance(1);original.advance(1)
    for a,b in zip(e.p,original.p):torch.testing.assert_close(a,b,atol=1e-9,rtol=1e-8)
    for seat,(a,b) in enumerate(zip(e.average(),original.average())):
        # At alpha=0 a zero-reference opponent hand never enters. Its arbitrary
        # zero-reach average need not match an unprotected counterfactual row.
        mask=r[0]>0 if alpha==0 and seat==1-protected else torch.ones(r.shape[-1],dtype=torch.bool)
        torch.testing.assert_close(a[:,:,mask],b[:,:,mask],atol=1e-9,rtol=1e-8)
    torch.testing.assert_close(e.choice_average(),original.choice_average(),atol=1e-9,rtol=1e-8)

@pytest.mark.parametrize('protected',[0,1])
@torch.no_grad()
def test_mixture_and_realization_average(protected):
    e,roots,r,_=make('cpu',0,protected,.5)
    e.gadget_p[:,1]=torch.linspace(.1,.9,r.shape[-1]);e.gadget_p[:,0]=1-e.gadget_p[:,1]
    expected=.5*roots[1-protected]*e.gadget_p[:,1]+.5*r
    torch.testing.assert_close(e.entered()[1-protected],expected)
    # In particular, exit mass is NOT renormalized away.
    assert float(expected.sum())<1
    torch.testing.assert_close(roots[1-protected]*e.average_factor(),expected)
    for _ in range(16):e.advance(1)
    e.close();p,reach,value,br=e.inspect()
    joint=sum((value[s][:,0]*e.entered(True)[s]).sum() for s in (0,1))
    assert abs(float(joint))<1e-9

@pytest.mark.parametrize('protected',[0,1])
@torch.no_grad()
def test_reference_and_saved_bounds_are_separate(protected):
    e,_,_,_=make('cpu',0,protected,.5);e.advance(32);e.close()
    solution=Solution(e,0,protected);solution.metrics={}
    plan=CommittedPlan.from_solution(solution)
    block=RegularizedBlock(plan,protected)
    h=next(h for h in plan.summary_index[protected] if h)
    summary=block.summary(h,'cpu')
    opponent=1-protected
    own=plan.root_own[opponent].clone();prefix=0
    for claim in range(h.bit_length()):
        if h&(1<<claim):
            if prefix.bit_count()%2==opponent:own*=plan.block(opponent).rows(prefix)[:,claim+1][None]
            prefix|=1<<claim
    expected=own/own.sum(-1,keepdim=True) if own.sum()>1e-30 else torch.full_like(own,1/own.shape[-1])
    torch.testing.assert_close(summary.opponent_reference,expected)
    torch.testing.assert_close(summary.opponent_value,plan.bounds[protected][:,plan.summary_index[protected][h]])

@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('protected',[0,1])
@pytest.mark.parametrize('alpha',[0.,.5,1.])
@torch.no_grad()
def test_fused_and_graph_agree_with_reference(actor,protected,alpha):
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    outputs=[]
    for mode in ('reference','fused','graph'):
        e,roots,r,net=make('cuda',actor,protected,alpha,graph=False)
        if mode=='reference':e.fused=False
        if mode=='graph':e.graph_requested=True;e.compile(*roots,e.optout.clone())
        e.advance(64);e.close()
        outputs.append([z.clone() for z in (*e.average(),e.choice_average(),*e.inspect()[2])])
    for result in outputs[1:]:
        for a,b in zip(outputs[0],result):torch.testing.assert_close(a,b,atol=4e-5,rtol=5e-4)
