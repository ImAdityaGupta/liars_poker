import pytest
import torch
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_selective_frontier import SelectiveFrontierTree,frontier_features,select_frontiers,half_refutation
from scripts.pbs_current_half_learning import CurrentHalfBroadEngine
from tests.test_pbs_block_response_service import small_search


@pytest.mark.parametrize('actor',[0,1])
def test_full_expansion_exactly_recovers_uniform_four_ply(actor):
    s=small_search();d,t=s.d,s.t
    shallow=SelectiveFrontierTree(d,t,0,actor)
    extensions=[m for m in shallow.masks if m.bit_count()==2]
    expanded=SelectiveFrontierTree(d,t,0,actor,extensions=extensions)
    dense=SharedMassTree(d,t,0,actor,depth=4,shared_calls=True)
    assert expanded.masks==dense.masks
    for key in ('parent','child','column','boundary','lasts','actors','degrees','offsets','uniform'):
        torch.testing.assert_close(getattr(expanded,key),getattr(dense,key),atol=0,rtol=0)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    results=[]
    for tree in (expanded,dense):
        engine=CurrentHalfBroadEngine(tree,s.net,1,refresh=4,graph=False,stable_numerics=True)
        results.append(engine.run(x,y,12,torch.tensor([9]),values=True))
    for key in ('sampled_policy','belief_policy'):
        torch.testing.assert_close(results[0][key],results[1][key],atol=0,rtol=0)
    for seat in (0,1):torch.testing.assert_close(results[0]['values'][seat],results[1]['values'][seat],atol=0,rtol=0)


def test_partial_expansion_preserves_all_legal_actions_and_whole_hand_infosets():
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,0,extensions=[3,5])
    assert {tree.masks[i].bit_count() for i in tree.boundary}=={2,4}
    for i,m in enumerate(tree.masks):
        off=int(tree.offsets[i]);degree=int(tree.degrees[i])
        if not degree:continue
        last=int(tree.lasts[i]);expected=[0]+list(range(last+2,tree.k+1))
        assert tree.column[off:off+degree].tolist()==expected
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    engine=CurrentHalfBroadEngine(tree,s.net,1,refresh=4,graph=False,stable_numerics=True)
    result=engine.run(x,y,16,torch.tensor([9]),values=True)
    assert all(torch.isfinite(v).all() for v in result['values'])
    for node in range(tree.n):
        off=int(tree.offsets[node]);n=int(tree.degrees[node])
        if n:torch.testing.assert_close(result['sampled_policy'][:,off:off+n].sum(1),torch.ones(1,3))


def test_exact_edge_budget_matches_built_tree():
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,0)
    x=torch.ones(1,3)/3;f=frontier_features(tree,tree.uniform,x,x)
    for method in ('reach','cf','cost','entropy','random'):
        selected=select_frontiers(f,len(f['masks']),method,edge_budget=40)
        new=SelectiveFrontierTree(s.d,s.t,0,0,extensions=selected)
        expected=sum(int(f['cost'][f['masks'].index(m)]) for m in selected)
        assert new.e-tree.e==expected and expected<=40


def test_root_action_bundles_include_all_nonterminal_opponent_replies():
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,0)
    x=torch.ones(1,3)/3;f=frontier_features(tree,tree.uniform,x,x)
    selected=set(select_frontiers(f,len(f['masks']),'bundle',edge_budget=100))
    for mask in selected:
        first=mask & -mask
        assert all(m in selected for m in f['masks'] if (m & -m)==first)
    assert sum(int(f['cost'][i]) for i,m in enumerate(f['masks']) if m in selected)<=100


def test_selection_is_public_and_counterfactual_weight_survives_zero_own_reach():
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,0)
    p=tree.uniform.clone();p[:,0:8]=0;p[:,0]=1 # P1 calls at the root.
    x=torch.ones(1,3)/3;f=frontier_features(tree,p,x,x)
    assert f['reach'].max()==0
    assert f['cfmax'].max()>0
    for method in ('reach','cf','cost','entropy','random'):
        chosen=select_frontiers(f,3,method)
        assert len(set(chosen))==3 and all(m.bit_count()==2 for m in chosen)


def test_counterfactual_refutation_ignores_own_preceding_action_probability():
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,0)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    p=tree.uniform.clone();q=p.clone()
    q[:,0:8]=0;q[:,0]=1
    base=half_refutation(tree,p,x,y,s.net,counterfactual=True)
    modified=half_refutation(tree,q,x,y,s.net,counterfactual=True)
    torch.testing.assert_close(base,modified,atol=0,rtol=0)


@pytest.mark.parametrize('actor',[0,1])
def test_refutation_matches_explicit_information_set_best_response(actor):
    s=small_search();tree=SelectiveFrontierTree(s.d,s.t,0,actor)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    p=tree.uniform.clone();got=half_refutation(tree,p,x,y,s.net)[0]
    reaches=tree.reaches(p,x,y);call=s.net.call_payoff
    if actor:call=call.transpose(1,2)
    expected=[]
    for node in tree.boundary.tolist():
        last=int(tree.lasts[node]);own=reaches[actor][0,node];opp=reaches[1-actor][0,node]
        choices=[]
        for h in range(3):
            scores=[sum(float(opp[j]*call[a,h,j])*(1 if a==last else -1) for j in range(3)) for a in range(last,8)]
            choices.append(last+max(range(len(scores)),key=lambda i:scores[i]))
        improvement=0.
        for a in range(last+1,8):
            for j in range(3):
                vals=[sum(float(.5*own[h]*call[b,h,j])*(1 if b==a else -1) for h in range(3) if choices[h]==a) for b in range(a,8)]
                improvement+=float(opp[j])*(max(vals)-vals[0])
        expected.append(improvement/float((x*(y@s.d.T)).sum()))
    torch.testing.assert_close(got,torch.tensor(expected),atol=2e-8,rtol=1e-5)
    assert bool((got>=0).all())
