import torch
from scripts.pbs18_core import game18,normalize,Tree
from scripts.pbs18_value_v2 import FeatureValueNet,ValidRangeWrapper


def test_actor_exchange_zero_sum_and_exact_final_call():
    torch.set_num_threads(1);torch.manual_seed(669)
    d,t,c=game18();net=FeatureValueNet(d,t,c,width=32)
    x=normalize(torch.rand(5,10));y=normalize(torch.rand(5,10));last=torch.tensor([0,3,6,12,17])
    a=net(last,x,y,0);b=net(last,y,x,1)
    torch.testing.assert_close(a[0],b[1]);torch.testing.assert_close(a[1],b[0])
    m=net.marginals(x,y)
    torch.testing.assert_close(sum((z*w).sum(1) for z,w in zip(a,m)),torch.zeros(5),atol=2e-7,rtol=0)
    ref=Tree(d,t,17,0).solve(x[-1:],y[-1:],updates=1)['values']
    for s in (0,1):torch.testing.assert_close(a[s][-1:],ref[s])


def test_all_claim_features_match_direct_conditioning():
    d,t,c=game18();net=FeatureValueNet(d,t,c,width=32)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand(3,10));last=torch.tensor([0,1,2])
    features,*_=net.features(last,x,y,0)
    got=features[:,-360:-180].reshape(3,10,18)
    expected=torch.einsum('ijk,bj->bik',t*d[:,:,None],y)/(y@d.T)[:,:,None]
    torch.testing.assert_close(got,expected)


def test_zero_reach_fallback_matches_explicit_uniform_belief():
    d,t,c=game18();net=FeatureValueNet(d,t,c,width=32)
    x=torch.zeros(2,10);y=normalize(torch.rand(2,10));last=torch.tensor([2,5])
    a=net(last,x,y,0);b=net(last,torch.full_like(x,.1),y,0)
    for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb)
