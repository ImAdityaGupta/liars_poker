import torch
from tests.test_pbs_sog import toy
from scripts.pbs_last_claim_game import LastClaimGame
from scripts.pbs_last_claim_game import TwoClaimGame


def enumeration(policy,truth,i,j,state=0,actor=0):
    out=0.
    for action,p in enumerate(policy[actor,state,i if actor==0 else j]):
        if p==0:continue
        if action==0:v=(1-2*truth[i,j,state-1])*(1-2*actor)
        else:v=enumeration(policy,truth,i,j,action,1-actor)
        out+=p*v
    return out


@torch.no_grad()
def test_last_claim_exact_eval_and_derivatives():
    d,t,x,y=toy();game=LastClaimGame(d/d.sum(),t)
    raw=torch.rand_like(game.uniform());raw*=game.legal[None,:,None]
    policy=raw/raw.sum(-1,keepdim=True)
    v=game.evaluate(policy);expected=d.new_tensor([[enumeration(policy,t,i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(v[0,0],expected)
    g,m,r=game.derivatives(policy,v)
    for seat,state,hand,action in [(0,0,1,1),(1,1,2,0),(0,2,1,3)]:
        eps=1e-6;a=policy.clone();b=policy.clone()
        a[seat,state,hand,action]+=eps;b[seat,state,hand,action]-=eps
        actual=((game.evaluate(a)[0,0]-game.evaluate(b)[0,0])*game.d).sum()/(2*eps)
        torch.testing.assert_close(actual,g[seat,state,hand,action]*(1-2*seat),atol=1e-9,rtol=1e-8)
    # Every private deal reaches the game root, and at most one decision of
    # either actor can occur at a particular strictly increasing latest claim.
    torch.testing.assert_close(r[:,0].sum(0),game.d)
    assert (r[:,1:].sum(0)<=game.d[None]+1e-12).all()


@torch.no_grad()
def test_two_claim_game_matches_independent_full_history_recursion():
    d,t,x,y=toy();game=TwoClaimGame(d/d.sum(),t)
    raw=torch.rand_like(game.uniform())*game.legal[None,:,None]
    policy=raw/raw.sum(-1,keepdim=True)
    def rec(i,j,history=0):
        actor=history.bit_count()%2;state=int(game.indices([history])[0]);out=0.
        for action,p in enumerate(policy[actor,state,i if actor==0 else j]):
            if p==0:continue
            if action==0:v=(1-2*t[i,j,history.bit_length()-1])*(1-2*actor)
            else:v=rec(i,j,history|(1<<(action-1)))
            out+=p*v
        return out
    v=game.evaluate(policy);expected=d.new_tensor([[rec(i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(v[0,0],expected)
    grad,_,_=game.derivatives(policy,v)
    for seat,history,hand,action in [(0,0,1,1),(1,1,2,0),(0,3,1,3)]:
        state=int(game.indices([history])[0]);a=policy.clone();b=policy.clone();eps=1e-6
        a[seat,state,hand,action]+=eps;b[seat,state,hand,action]-=eps
        actual=((game.evaluate(a)[0,0]-game.evaluate(b)[0,0])*game.d).sum()/(2*eps)
        torch.testing.assert_close(actual,grad[seat,state,hand,action]*(1-2*seat),atol=1e-9,rtol=1e-8)
def test_private_policy_mixture_uses_own_action_likelihoods():
    import torch
    from scripts.pbs_last_claim_game import CompactPolicyMixture
    torch.manual_seed(319)
    policies=torch.rand(3,2,6,4,6,dtype=torch.float64)
    policies/=policies.sum(-1,keepdim=True);weights=torch.tensor([.2,.3,.5],dtype=torch.float64)
    api=CompactPolicyMixture(policies,weights)
    for actor,history in [(0,0),(1,1),(0,3),(1,7),(0,15)]:
        reach=weights[:,None].expand(3,4).clone();prefix=0
        for claim in range(history.bit_length()):
            if not history>>claim&1:continue
            if prefix.bit_count()%2==actor:reach*=policies[:,actor,prefix.bit_length(),:,claim+1]
            prefix|=1<<claim
        expected=(reach[:,:,None]*policies[:,actor,history.bit_length()]).sum(0)/reach.sum(0)[:,None]
        torch.testing.assert_close(api.tensor_probabilities([history],actor)[0],expected,rtol=1e-12,atol=1e-14)
def test_compact_average_normalizes_tiny_positive_action_masses():
    from scripts.run_pbs_last_claim_learning import Learner
    from types import SimpleNamespace
    import torch
    p=torch.tensor([[[[.2,.3,.5],[.7,.1,.2]]]],dtype=torch.float32)
    learner=SimpleNamespace(sums=p*1e-36,uniform=torch.full_like(p,1/3))
    average=Learner.average(learner)
    torch.testing.assert_close(average,p,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(average.sum(-1),torch.ones_like(average[...,0]))


def test_compact_mixture_preserves_posterior_after_tiny_likelihood():
    from scripts.pbs_last_claim_game import CompactPolicyMixture
    import torch
    p=torch.zeros(2,2,4,1,4,dtype=torch.float32)
    p[:,:,:,:,0]=1
    p[0,0,0,0]=torch.tensor([0.,1e-35,0.,1.])
    p[1,0,0,0]=torch.tensor([0.,1e-36,0.,1.])
    p[0,0,2,0]=torch.tensor([1.,0.,0.,0.])
    p[1,0,2,0]=torch.tensor([0.,0.,0.,1.])
    mixture=CompactPolicyMixture(p,torch.ones(2))
    got=mixture.tensor_probabilities([3],0)[0,0]
    torch.testing.assert_close(got,torch.tensor([10/11,0.,0.,1/11]),rtol=1e-6,atol=1e-7)
