import torch
import pytest
from tests.test_pbs_sog import toy
from scripts.pbs_sog import SOGEngine
from scripts.pbs_sog_range_mixture import RangeMixtureEngine
from scripts.pbs_gsg_search import GSGTree


@torch.no_grad()
def test_alpha_one_is_original_engine():
    d,t,x,y=toy();tr=GSGTree(3,0,1,'cpu',4);results=[]
    for cls in (SOGEngine,RangeMixtureEngine):
        e=cls(tr,d,t,protected=0,graph=False,**({'alpha':1.} if cls is RangeMixtureEngine else {}))
        e.configure(x,y,torch.zeros_like(x));e.advance(24)
        results.append([z.clone() for z in (*e.p,*e.sums,e.gadget_p,e.gadget_sum)])
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0)


@torch.no_grad()
def test_mixture_enters_and_averages_same_reach_factor():
    d,t,x,y=toy();tr=GSGTree(3,0,1,'cpu',4);prior=d.new_tensor([[.7,.2,.1]])
    for protected in (0,1):
        e=RangeMixtureEngine(tr,d,t,protected=protected,graph=False,alpha=.5,prior=prior)
        e.configure(x,y,torch.zeros_like(x));e.gadget_p[:,1]=d.new_tensor([.1,.3,.8]);e.gadget_p[:,0]=1-e.gadget_p[:,1]
        s=1-protected;oldp=e.p[s].clone();factor=e.entered()[s]/e.base[s]
        expected=e.reaches(e.p,*e.ones)[s][:,tr.parents[s]]*oldp*factor[:,None]
        torch.testing.assert_close(e.entered()[s],.5*e.base[s]*e.gadget_p[:,1]+.5*prior)
        e.advance(1);torch.testing.assert_close(e.sums[s],expected,atol=1e-14,rtol=1e-12)


@torch.no_grad()
def test_node_counterfactual_averages_match_saved_root_accumulation():
    d,t,x,y=toy();tr=GSGTree(3,-1,0,'cpu',4)
    e=RangeMixtureEngine(tr,d,t,graph=False,bound_mode='mean_cf')
    e.configure(x,y);expected=[torch.zeros_like(z) for z in e.node_value_sum]
    for it in range(64):
        reach=e.reaches(e.p,*e.entered())
        for s in (0,1):expected[s].add_((it+1)*e.backup(e.p,reach,s,None)[0])
        e.advance(1)
    for a,b in zip(expected,e.node_value_sum):torch.testing.assert_close(a,b,rtol=0,atol=0)
    torch.testing.assert_close(e.node_value_sum[0][:,0],e.value_sum[0],rtol=0,atol=0)
    old=[z.clone() for z in e.node_value_sum];e.inspect()
    for a,b in zip(old,e.node_value_sum):torch.testing.assert_close(a,b,rtol=0,atol=0)


@torch.no_grad()
def test_neural_summary_reuses_the_correct_phase_zero_prediction():
    from scripts.pbs18_core import game18
    from scripts.pbs_fixed_seat import SeatValue
    d,t,c=game18('cpu');d,t,c=d.double(),t.double(),c.double()
    net=SeatValue(d,t,c,width=16).double();net.trunk[-1].weight.normal_(std=.01)
    tr=GSGTree(t.shape[-1],12,0,'cpu',2)
    e=RangeMixtureEngine(tr,d,t,net=net,graph=False,bound_mode='mean_cf')
    x=d.new_full((1,len(d)),1/len(d));y=x.clone();e.configure(x,y)
    expected=[torch.zeros_like(z) for z in e.node_value_sum]
    for it in range(12):
        reach=e.reaches(e.p,*e.entered())
        for s in (0,1):
            leaves=e.leaves(reach,s)
            expected[s].add_((it+1)*e.backup(e.p,reach,s,leaves)[0])
        e.advance(1)
    for a,b in zip(expected,e.node_value_sum):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)


@torch.no_grad()
def test_range_mixture_gpu_graph_matches_eager():
    if not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y=toy('cuda');tr=GSGTree(3,0,1,'cuda',4);results=[]
    for graph in (False,True):
        e=RangeMixtureEngine(tr,d,t,protected=0,graph=graph,alpha=.5,prior=y,bound_mode='mean_cf')
        e.compile(x,y,torch.zeros_like(x));e.advance(64)
        results.append([z.clone() for z in (*e.p,*e.sums,e.gadget_p,e.gadget_sum,*e.node_value_sum)])
        e.close()
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)
