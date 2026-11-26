import torch
from scripts.pbs_half_call_baseline import best_action_then_call,HalfCallValue
from scripts.pbs55_runtime import game55
from scripts.pbs18_value_v2 import valid_range


def test_one_action_matches_explicit_legal_policy_both_seats():
    torch.manual_seed(71)
    d=torch.rand(3,4,dtype=torch.float64);d[1,2]=0;d/=d.sum()
    truth=(torch.rand(5,3,4)>.5).double();call=(1-2*truth)*d
    x=valid_range(torch.tensor([[1.,0.,2.],[0.,1.,0.]],dtype=d.dtype))
    y=valid_range(torch.tensor([[0.,1.,2.,1.],[1.,0.,0.,0.]],dtype=d.dtype))
    for actor in (0,1):
        for last in (0,2,4):
            got=best_action_then_call(d,call,last,x,y,actor)
            u=torch.cat((call[last:last+1],-call[last+1:]),0)*(1-2*actor)
            for n in range(2):
                pi=torch.zeros((len(u),d.shape[actor]),dtype=d.dtype)
                for hand in range(d.shape[actor]):
                    # Action can depend on own hand, never on actual other hand.
                    vals=(u[:,hand,:]*y[n]).sum(1) if actor==0 else -(u[:,:,hand]*x[n]).sum(1)
                    pi[vals.argmax(),hand]=1
                matrix=(u*(pi[:,:,None] if actor==0 else pi[:,None,:])).sum(0)
                expected=(matrix@y[n]/(y[n]@d.T).clamp_min(1e-30),-(x[n]@matrix)/(x[n]@d).clamp_min(1e-30))
                for seat in (0,1):torch.testing.assert_close(got[seat][n],expected[seat],atol=1e-12,rtol=1e-12)
                joint=d*x[n,:,None]*y[n,None,:]
                assert abs(float((got[0][n]*joint.sum(1)).sum()+(got[1][n]*joint.sum(0)).sum()))<1e-12


def test_matched_features_initialization_offsets_and_cached_path():
    torch.set_num_threads(1)
    d,t,c=game55('cpu')
    torch.manual_seed(14);a=HalfCallValue(d,t,c,offset='call',width=32)
    torch.manual_seed(14);b=HalfCallValue(d,t,c,offset='half',width=32)
    assert all(torch.equal(v,dict(b.named_parameters())[k]) for k,v in a.named_parameters())
    x,y=valid_range(torch.rand(4,len(c))),valid_range(torch.rand(4,len(c)))
    last=torch.tensor([0,25,61,68]);actor=torch.tensor([0,1,0,1])
    with torch.no_grad():
        fa=a.features(last,x,y,actor);fb=b.features(last,x,y,actor)
        assert torch.equal(fa[0],fb[0])
        call=a.call_values(last,x,y,actor)
        one=tuple(torch.cat([best_action_then_call(d,a.call_payoff,int(last[i]),x[i:i+1],y[i:i+1],int(actor[i]))[s] for i in range(4)]) for s in (0,1))
        for net,expected in ((a,call),(b,tuple(.5*(call[s]+one[s]) for s in (0,1)))):
            direct=net(last,x,y,actor);cached=net.from_cached(fa[0],*net.marginals(x,y))
            for s in (0,1):
                torch.testing.assert_close(direct[s],expected[s],atol=2e-6,rtol=2e-6)
                torch.testing.assert_close(direct[s],cached[s],atol=2e-6,rtol=2e-6)
