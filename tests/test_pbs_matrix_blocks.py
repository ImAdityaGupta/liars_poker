import pytest
import torch
from scripts.pbs_matrix_blocks import MatrixBlockTree,MatrixBlockEngine,MatrixBlockSearch
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_general_block_response import Topology
from tests.test_pbs_sog import toy


def fixture(device='cpu'):
    d,t,x,y=toy(device)
    extra=torch.tensor([[0.,1.,1.],[1.,0.,0.],[1.,0.,1.]],device=device,dtype=d.dtype)
    t=torch.cat((t,extra[:,:,None],(1-extra)[:,:,None]),2)
    net=ChoiceMatrixValue(d,t)
    with torch.no_grad():net.correction.normal_(std=.7);net.prepare()
    return d,t,x,y,net


def pair_value(e,p,cp,i,j,node=0):
    tr=e.tree;actor=int(tr.actors[node]);last=int(tr.lasts[node])
    if not int(tr.degrees[node]):
        at=tr.boundary.cpu().tolist().index(node);h,k=(i,j) if actor==0 else (j,i)
        c=float(e.test_net.call_utility[last,h,k]);m=float((e.test_net.call_utility+e.test_net.correction).clamp(-1,1)[last,h,k])
        return (1 if actor==0 else -1)*(float(cp[at,0,h])*c+float(cp[at,1,h])*m)
    value=0.
    for edge in range(int(tr.offsets[node]),int(tr.offsets[node]+tr.degrees[node])):
        prob=float(p[actor][0,int(tr.local[edge]),i if actor==0 else j])
        payoff=(2*float(e.truth[i,j,last])-1)*(1 if actor==1 else -1) if int(tr.column[edge])==0 else pair_value(e,p,cp,i,j,int(tr.child[edge]))
        value+=prob*payoff
    return value


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('depth',[1,2,3,4])
def test_values_match_pairwise_enumeration(actor,depth):
    d,t,x,y,net=fixture();tr=MatrixBlockTree(5,-1,actor,'cpu',depth)
    e=MatrixBlockEngine(tr,d,t,net=net,graph=False,leaf_chunk=2);e.test_net=net
    e.stream(x,y,40,{},lambda *args:None)
    p,reach,v,br=e.inspect();cp=e.choice_average()
    exact=d.new_tensor([[pair_value(e,p,cp,i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(v[0][:,0],((d*exact)*y[0]).sum(1)[None],rtol=1e-10,atol=1e-11)
    torch.testing.assert_close(v[1][:,0],-((d*exact)*x[0,:,None]).sum(0)[None],rtol=1e-10,atol=1e-11)
    for s in (0,1):assert (br[s][:,0]>=v[s][:,0]-1e-10).all()
    torch.testing.assert_close((v[0][:,0]*x).sum(),-(v[1][:,0]*y).sum())


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
def test_even_blocks_match_existing_explicit_cfr(actor):
    d,t,x,y,net=fixture()
    a=MatrixBlockEngine(MatrixBlockTree(5,-1,actor,'cpu',2),d,t,net=net,graph=False)
    b=FastExplicitChoiceEngine(GSGTree(5,-1,actor,'cpu',2),d,t,net=net,graph=False)
    a.stream(x,y,80,{},lambda *args:None);b.configure(x,y);b.advance(80)
    assert a.tree.masks==b.tree.masks
    for aa,bb in zip((*a.p,*a.reg,*a.sums,a.choice_average(),*a.inspect()[2]),
                     (*b.p,*b.reg,*b.sums,b.choice_average(),*b.inspect()[2])):
        torch.testing.assert_close(aa,bb,rtol=1e-9,atol=1e-10)


@torch.no_grad()
def test_linear_realization_moments_and_zero_own_support():
    d,t,x,y,net=fixture();x[0,0]=0
    tr=MatrixBlockTree(5,-1,0,'cpu',3)
    e=MatrixBlockEngine(tr,d,t,net=net,graph=False);e.configure(x,y)
    expected=[torch.zeros_like(p) for p in e.p];choices=torch.zeros_like(e.choice_sum)
    for it in range(1,25):
        p=[v.clone() for v in e.p];cp=e.choice_p.clone()
        reach=tr.reaches(p,*e.ones)
        for s in (0,1):expected[s]+=it*reach[s][:,tr.parents[s]]*p[s]
        choices+=it*reach[tr.frontier_actor][:,tr.boundary].reshape(-1,3)[:,None]*cp
        got={}
        e.step(lambda pp,bb:got.update(p=[z.clone() for z in pp],b=[z.clone() for z in bb]))
        for s in (0,1):
            torch.testing.assert_close(got['p'][s],p[s],rtol=0,atol=0)
            torch.testing.assert_close(got['b'][s],e.normalize(expected[s],s))
    for s in (0,1):torch.testing.assert_close(e.sums[s],expected[s])
    torch.testing.assert_close(e.choice_sum,choices)
    assert e.sums[0][...,0].sum()>0,'Zero root support must not erase counterfactual averaging'


@torch.no_grad()
def test_resume_restores_frontier_regrets_and_averages():
    d,t,x,y,net=fixture();tr=MatrixBlockTree(5,-1,0,'cpu',3)
    a=MatrixBlockEngine(tr,d,t,net=net,graph=False);a.stream(x,y,40,{},lambda *args:None)
    b=MatrixBlockEngine(tr,d,t,net=net,graph=False);b.stream(x,y,17,{},lambda *args:None)
    state=b.checkpoint_state();c=MatrixBlockEngine(tr,d,t,net=net,graph=False)
    c.stream(x,y,40,{},lambda *args:None,resume=state)
    for aa,bb in zip((*a.p,*a.reg,*a.sums,a.choice_reg,a.choice_sum),(*c.p,*c.reg,*c.sums,c.choice_reg,c.choice_sum)):
        torch.testing.assert_close(aa,bb,rtol=0,atol=0)


def test_block_handoff_and_a011_schedule():
    d,t,x,y,net=fixture();s=MatrixBlockSearch(d,t,net)
    tr=MatrixBlockTree(5,-1,0,'cpu',4);topo=Topology(tr)
    assert topo.route(0,1|2)[2] is None,'P1 second decision remains in opening block'
    assert topo.route(0,1|2|4|8)[2]==15
    assert [s.budget(c) for c in (-1,22,23,47,48)]==[4096,4096,2048,2048,512]


@torch.no_grad()
def test_full_hand_rows_and_batched_block_scoring():
    from scripts.pbs_matrix_blocks import MatrixBlockRows
    from scripts.pbs_gsg_eval import BlockRows,initial_state,play_block
    d,t,x,y,net=fixture();tr=MatrixBlockTree(5,-1,0,'cpu',3)
    xx=torch.cat((x,x.flip(-1)));yy=torch.cat((y,y.flip(-1)))
    e=MatrixBlockEngine(tr,d,t,2,net=net,graph=False);e.stream(xx,yy,40,{},lambda *args:None)
    mapping=dict(p1=torch.arange(3),p2=torch.arange(3))
    original=BlockRows(tr,e.p,e.sums,mapping,d,t,xx,yy,raw_beliefs=True)
    fast=MatrixBlockRows(tr,e.p,e.sums)
    for node,degree in enumerate(fast.degree):
        if degree:
            for a,b in zip(original.rows(node),fast.rows(node)):torch.testing.assert_close(a,b)
    class UniformOpponent:
        def probabilities(self,history,actor,columns,device):
            return d.new_full((1,len(columns),3),1/len(columns))
    for i in range(2):
        single=MatrixBlockEngine(tr,d,t,net=net,graph=False)
        single.stream(xx[i:i+1],yy[i:i+1],40,{},lambda *args:None)
        a=MatrixBlockRows(tr,tuple(p[i:i+1] for p in e.p),tuple(p[i:i+1] for p in e.sums))
        b=MatrixBlockRows(tr,single.p,single.sums)
        state=initial_state(d,i,411+i,40)
        state.update(x=xx[i:i+1],y=yy[i:i+1])
        aa=play_block(d,t,a,UniformOpponent(),state);bb=play_block(d,t,b,UniformOpponent(),state)
        for key in ('history','done','actions','rng'):assert aa[key]==bb[key]
        for key in ('x','y','joint'):torch.testing.assert_close(aa[key],bb[key])


@torch.no_grad()
def test_cuda_graph_batch_and_chunk_parity():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    d,t,x,y,net=fixture('cuda');tr=MatrixBlockTree(5,-1,1,'cuda',3)
    xx=torch.cat((x,x.flip(-1)));yy=torch.cat((y,y.flip(-1)))
    results=[]
    for graph,chunk in ((False,1),(True,4096)):
        e=MatrixBlockEngine(tr,d,t,2,net=net,graph=graph,leaf_chunk=chunk)
        e.stream(xx,yy,64,{},lambda *args:None)
        results.append([z.clone() for z in (*e.p,*e.sums,e.choice_reg,e.choice_sum,*e.inspect()[2])]);e.close()
    for aa,bb in zip(*results):torch.testing.assert_close(aa,bb,rtol=1e-9,atol=1e-10)
    for i in range(2):
        e=MatrixBlockEngine(tr,d,t,1,net=net,graph=False)
        e.stream(xx[i:i+1],yy[i:i+1],64,{},lambda *args:None)
        for a,b in zip((*e.p,*e.sums),results[0][:4]):torch.testing.assert_close(a,b[i:i+1],rtol=1e-9,atol=1e-10)
