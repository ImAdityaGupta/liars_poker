from itertools import combinations
from math import comb
import numpy as np
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import save_policy
from liars_poker.training.hybrid_prefix import HybridPrefix
from scripts.showdown_four_meta_core import Game,load,public_histories
from scripts.showdown_fixed_target_backward import solve_p2,export_attacker


def test_backward_matches_independent_hidden_hand_recursion(tmp_path,monkeypatch):
    torch.set_num_threads(1);torch.manual_seed(5)
    spec=GameSpec(3,4,1,('RankHigh','Pair'),True,False,2)
    policy=NeuralPolicy(spec,hidden_sizes=(8,));prefix=HybridPrefix(spec,'cpu')
    for table in prefix.average:table.uniform_(0,1)
    save_policy(policy,str(tmp_path/'target'));prefix.export(tmp_path/'target')
    g=Game(load(tmp_path/'target','cpu'));k=g.k
    leaves=torch.rand((comb(k,4),len(g.pairs)))*2-1
    direct=lambda h:torch.zeros((len(h),len(g.hands[1])),dtype=torch.long)
    got=solve_p2(g,leaves,g,direct=direct,batch=7,leaf_batch=5)
    probs={}
    for d in (0,2):
        for hist in combinations(range(k),d):
            h=g.history(torch.tensor([hist],dtype=torch.long))
            probs[hist]=g.probabilities(h,0)[0].double().numpy()
    weights=np.zeros((len(g.hands[0]),len(g.hands[1])))
    weights[g.pairs[:,0],g.pairs[:,1]]=g.weights.numpy()
    truth=g.truth[0].numpy()*2-1
    leaf_map={tuple(h):leaves[i].numpy() for i,h in enumerate(public_histories(k,4))}
    pair_map=g.pair_index.numpy()
    def recurse(hist,x,reach,mode):
        if len(hist)==4:
            return sum(-reach[y]*leaf_map[hist][pair_map[y,x]] for y in range(len(reach)) if pair_map[y,x]>=0)
        actor=len(hist)%2
        if actor==0:
            p=probs[hist]
            value=np.dot(reach*p[:,0],truth[:,x,hist[-1]]) if hist else 0.
            for c in range(hist[-1]+1 if hist else 0,k):
                value+=recurse(hist+(c,),x,reach*p[:,c+1],mode)
            return value
        values=[np.dot(reach,-truth[:,x,hist[-1]])]
        for c in range(hist[-1]+1,k):values.append(recurse(hist+(c,),x,reach,mode))
        if mode=='optimal':return max(values)
        if mode=='call':return values[0]
        h=g.history(torch.tensor([hist],dtype=torch.long))
        p=g.probabilities(h,1)[0,x].double().numpy()
        return values[0]*p[0]+sum(v*p[c+1] for v,c in zip(values[1:],range(hist[-1]+1,k)))
    expected=[sum(recurse((),x,weights[:,x],mode) for x in range(weights.shape[1])) for mode in ('optimal','call','mixed')]
    np.testing.assert_allclose(got['utility'],expected,atol=2e-7,rtol=0)
    # Batching must not change the policy or value.
    other=solve_p2(g,leaves,g,direct=direct,batch=13,leaf_batch=31)
    np.testing.assert_allclose(got['utility'],other['utility'],atol=1e-12,rtol=0)
    assert torch.equal(got['actions3'],other['actions3'])
    export_attacker(g,got,tmp_path/'target',tmp_path/'attacker')
    actual=Game(load(tmp_path/'attacker','cpu'))
    for depth,key in ((1,'actions1'),(3,'actions3')):
        hist=torch.tensor(public_histories(k,depth))
        p=actual.probabilities(g.history(hist),1)
        assert torch.equal(p.argmax(-1),got[key].long())
        assert (p.max(-1).values==1).all()
    # Fresh whole-game replay matches the existing evaluator, independently of
    # the leaf-table objective. This checks utility signs, hand weights and RNG.
    from scripts.run_showdown_fixed_target_backward import replay
    from scripts import run_showdown_four_meta as runner
    from scripts.showdown_four_meta_core import D1Oracle
    from liars_poker.eval.gpu_sampled_best_response import counter_uniforms
    monkeypatch.setattr(runner,'load',lambda path:load(path,'cpu'))
    draws=counter_uniforms(281731,0,128,k+2,1)
    for method,path in (('cfr',tmp_path/'target'),('backward',tmp_path/'attacker')):
        values=replay(g,g,D1Oracle(g.policy,1),got,draws,method)
        assert runner.optimized_replay(tmp_path/'evaluation',method,tmp_path/'target',path,0,
            dict(eval_games=128,seed=81731),float('inf'))
        old=np.load(tmp_path/'evaluation/evaluations'/method/'scores_000000000.npy')
        np.testing.assert_allclose(values,old,atol=1e-12,rtol=0)
    from scripts.showdown_menu_replay import replay_menu
    converted=dict(actions={1:got['actions1'],3:got['actions3']},menu_actions=None)
    via_menu=replay_menu(g,converted,[D1Oracle(g.policy,1)],draws)
    np.testing.assert_allclose(via_menu,replay(g,g,D1Oracle(g.policy,1),got,draws,'backward'),atol=1e-12,rtol=0)
    # A private menu row that always selects one option must reproduce the
    # single-option policy, regardless of the unselected continuation.
    converted['menu_actions']=torch.ones((comb(k,4),len(g.hands[1])),dtype=torch.int16)
    np.testing.assert_allclose(replay_menu(g,converted,[None,D1Oracle(g.policy,1)],draws),via_menu,atol=1e-12,rtol=0)
    np.testing.assert_allclose(replay_menu(g,converted,[D1Oracle(g.policy,1),g],draws),
                              replay_menu(g,converted,[g],draws),atol=1e-12,rtol=0)
    np.testing.assert_allclose(replay_menu(g,converted,[g,None],draws),
                              replay_menu(g,converted,[None],draws),atol=1e-12,rtol=0)
