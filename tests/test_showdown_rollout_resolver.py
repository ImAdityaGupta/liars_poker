import torch
from scripts.showdown_rollout_resolver import solve_menu,worst_value,uniforms,root_seed,menu_values


def test_menu_choice_observes_action_and_private_hand():
    # One own hand, two opponent hands. A root-only menu choice would produce
    # zero here; observing the action lets opponent get own value -1 always.
    v=torch.tensor([[[[1.,-1.],[-1.,1.]], [[-1.,1.],[1.,-1.]]]])
    joint=torch.tensor([[.3,.7]]);p=torch.tensor([[.5,.5]])
    assert abs(float(worst_value(v,joint,p))+1)<1e-6
    actual=0.
    for a in range(2):
        for y in range(2):
            actual+=min(sum(float(joint[x,y]*p[x,a]*v[x,y,a,k]) for x in range(1)) for k in range(2))
    assert abs(actual-float(worst_value(v,joint,p)))<1e-6


def test_solver_improves_hand_dependent_decisions():
    # Actions have different values by own hand, independent of menu.
    v=torch.tensor([[[[1.,1.],[-1.,-1.]]],[[[-1.,-1.],[1.,1.]]]])
    joint=torch.tensor([[.4],[.6]]);ref=torch.full((2,2),.5)
    p,s=solve_menu(v,joint,ref,100,checkpoints=(20,100))
    assert p[0,0]>.999 and p[1,1]>.999
    assert worst_value(v,joint,p)>worst_value(v,joint,ref)+.99
    torch.testing.assert_close(s[100],p)


def test_solver_hidden_hands_and_zero_support():
    torch.manual_seed(31)
    v=torch.rand(3,4,5,3)*2-1;j=torch.rand(3,4);j[2]=0;j/=j.sum()
    ref=torch.softmax(torch.rand(3,5),1)
    p,_=solve_menu(v,j,ref,200)
    torch.testing.assert_close(p.sum(1),torch.ones(3))
    torch.testing.assert_close(p[2],ref[2])
    assert torch.isfinite(p).all() and (p>=0).all()
    assert worst_value(v,j,p)>=worst_value(v,j,ref)-.01


def test_keyed_randomness_is_order_and_batch_invariant():
    ids=torch.arange(23);rep=ids%4;seed=root_seed((2,5,7,11),123,0)
    a=uniforms(ids,rep,8,seed)
    b=torch.cat([uniforms(x,x%4,8,seed) for x in ids.split(3)])
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    torch.testing.assert_close(uniforms(ids.flip(0),rep.flip(0),8,seed).flip(0),a,rtol=0,atol=0)
    assert ((a>0)&(a<1)).all()
    assert not torch.equal(a,uniforms(ids,rep,8,root_seed((2,5,7,11),123,1)))


def test_rollouts_split_calls_exactly_in_both_seats():
    class Game:
        device='cpu';hands=[torch.zeros(2,1),torch.zeros(3,1)]
        pairs=torch.cartesian_prod(torch.arange(2),torch.arange(3))
        def __init__(self,k):
            self.k=k;torch.manual_seed(11);self.truth=[(torch.rand(2,3,k)>.5).double()]
        def last(self,h):return torch.where(h.bool(),torch.arange(self.k),-1).max(1).values
        def terminal(self,last,pair,actor):
            v=(2*self.truth[0][pair[:,0],pair[:,1],last]-1).float()
            return v if actor==1 else -v
        def actual_probs(self,h,hands,actor):
            p=torch.zeros(len(h),self.k+1);p[:,0]=.3;p[:,-1]=.7
            return p
    class Oracle:
        def __init__(self,k):self.k=k
        def actions(self,h,hand):return torch.full((len(h),),self.k,dtype=torch.long)
    for seat in (0,1):
        g=Game(6+seat);key=tuple(range(4+seat));oracle=Oracle(g.k)
        v,cols=menu_values(g,oracle,key,3,123,trajectory_batch=7)
        w,_=menu_values(g,oracle,key,3,123,trajectory_batch=100)
        torch.testing.assert_close(v,w,rtol=0,atol=0)
        t=(2*g.truth[0]-1).float();t=t if seat==0 else t.transpose(0,1)
        torch.testing.assert_close(v[:,:,0],-t[:,:,-3,None].expand(-1,-1,3))
        torch.testing.assert_close(v[:,:,1,0],.3*t[:,:,-2]-.7*t[:,:,-1])
        torch.testing.assert_close(v[:,:,1,1],-t[:,:,-1])
        torch.testing.assert_close(v[:,:,1,2],t[:,:,-2])
        torch.testing.assert_close(v[:,:,2],t[:,:,-1,None].expand(-1,-1,3))
