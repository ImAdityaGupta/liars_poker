import torch
from scripts.pbs_call_teacher_research import diverse_ids,frontier_weights,CallTeacher
from scripts.pbs_protected_supervision import META
from scripts.pbs18_core import normalize


def test_frontier_weights_protect_nonterminal_opening_per_fold():
    d=dict(last=torch.tensor([10,12,40,60,11,13,42,61]),
           query_ply=torch.tensor([4,4,6,4,4,4,6,4]),
           query_kind=torch.tensor([0,1,0,0,0,1,0,0]),
           validation=torch.tensor([False]*4+[True]*4))
    w=frontier_weights(d)
    for start in (0,4):
        torch.testing.assert_close(w[start:start+2].sum(),torch.tensor(.65))
        torch.testing.assert_close(w[start+2],torch.tensor(.25))
        torch.testing.assert_close(w[start+3],torch.tensor(.1))


def test_diverse_ids_deduplicates_histories_before_repeats():
    q=dict(last=torch.tensor([10,10,10,10,11,11]),actor=torch.zeros(6,dtype=torch.long),
           query_kind=torch.tensor([0,1,0,1,0,1]),history_lo=torch.tensor([3,3,5,9,11,15]),
           history_hi=torch.zeros(6,dtype=torch.long))
    ix=diverse_ids(q,torch.arange(6),per_key=3)
    assert len(ix)==5
    assert len(q['history_lo'][ix[:3]].unique())==3
    assert torch.equal(ix,diverse_ids(q,torch.arange(6),per_key=3))


def test_call_teacher_terminal_values_zero_sum_and_no_hand_leakage():
    torch.set_num_threads(1);torch.manual_seed(13)
    d=torch.rand(3,3);d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(3,3,5)>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    q=dict(last=torch.tensor([2,2]),actor=torch.tensor([0,0]),
           x=normalize(torch.rand(2,3)),y=normalize(torch.rand(2,3)))
    for k in META:q[k]=torch.zeros(2,dtype=torch.long)
    teacher=CallTeacher(d,truth,updates=64,terminal_updates=128)
    r,_=teacher.solve(q,torch.arange(2))
    joint=d[None]*q['x'][:,:,None]*q['y'][:,None,:]
    total=(r['v0']*joint.sum(2)).sum(1)+(r['v1']*joint.sum(1)).sum(1)
    torch.testing.assert_close(total,torch.zeros_like(total),atol=2e-7,rtol=0)
    assert bool((r['teacher_kind']==0).all())
    assert float(r['restricted_gap_percent'].min())>=-1e-4


def test_half_leaf_values_equal_explicit_fixed_payoff_game():
    from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
    from scripts.pbs_simple_leaf_search import SimpleLeafEngine
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_compact_runtime import SharedMassTree
    torch.set_num_threads(1);torch.manual_seed(71)
    d=torch.rand(3,3);d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(3,3,6)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    c=torch.tensor([[2,1,1,1,0,0],[0,2,1,1,1,0],[1,0,2,1,0,1]]).float()
    net=HalfCallValue(d,t,c,width=16)
    x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    for actor in (0,1):
        tr=SharedMassTree(d,t,0,actor,depth=2)
        e=SimpleLeafEngine(tr,net,2,mode='half',graph=False)
        r=e.run(x,y,128);p=e.pack(*e.averages[0])
        explicit=HalfExtensionTree(d,t,0,actor)
        full=extend_half_policy(explicit,tr,p,x,y,net.call_payoff)
        actual=explicit.evaluate(full,x,y)
        for s in (0,1):torch.testing.assert_close(r['values'][s],actual['values'][s],atol=2e-6,rtol=2e-6)
        assert float(actual['gap_percent'].min())>=-1e-4


def test_call_residual_zero_network_matches_fixed_call_and_captures_frontier():
    from scripts.pbs_call_teacher_research import CallResidualSearch
    from scripts.pbs_representation import RepresentationValue
    from scripts.pbs_simple_leaf_search import SimpleLeafEngine
    from scripts.pbs_protected_supervision import ProtectedCapture
    from tests.test_pbs_simple_leaves import tiny
    d,t,c=tiny();net=RepresentationValue(d,t,c,kind='augmented_density',width=16).eval()
    x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    capture=ProtectedCapture('cpu',23,captures=2);capture.set_context([1,1],32)
    search=CallResidualSearch(d,t,net,terminal_cutoff=0,capture=capture,batches=(2,2,2))
    search.depth=lambda last:2
    for actor in (0,1):
        result=search.solve(0,actor,x,y,32)
        reference=SimpleLeafEngine(search.tree(0,actor),net,2,mode='call',graph=False).run(x,y,32)
        for seat in (0,1):torch.testing.assert_close(result['values'][seat],reference['values'][seat],atol=2e-5,rtol=2e-5)
    queries=capture.finish();assert queries is not None
    assert bool((queries['query_ply']==3).all())


def test_exact_average_oracle_scores_current_factors_not_average_factors():
    from scripts.pbs_half_oracle_audit import HalfOracleEngine
    from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_compact_runtime import SharedMassTree
    from tests.test_pbs_simple_leaves import tiny
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    torch.manual_seed(164);x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    for actor in (0,1):
        short=SharedMassTree(d,t,0,actor,depth=2)
        e=HalfOracleEngine(short,net,2,graph=False)
        e.x.copy_(x);e.y.copy_(y);e.reset()
        p=short.normalize_strategy(torch.rand_like(e.pack(e.p0,e.p1)))
        ap=short.normalize_strategy(torch.rand_like(p))
        e.p0.copy_(e.unpack(p)[0]);e.p1.copy_(e.unpack(p)[1])
        for j,z in enumerate(e.unpack(ap)):e.averages[0][j].copy_(z)
        e.phase=0;e.correcting=True
        _,_,got=e.backup()
        fulltree=HalfExtensionTree(d,t,0,actor)
        full=extend_half_policy(fulltree,short,ap,x,y,net.call_payoff)
        # Replace just the first two decisions by current play, retaining the
        # suffix action chosen from average beliefs. Prefix layout is shared.
        n=sum(len(level['edges']) for level in short.levels[:2])
        full[:,:n]=p[:,:n]
        v,_=fulltree.backup(full,fulltree.reaches(full,x,y))
        for seat in (0,1):torch.testing.assert_close(got[seat],v[seat][:,0],atol=2e-7,rtol=2e-6)


def test_broad_exact_oracle_matches_two_action_solver():
    from scripts.pbs_half_oracle_audit import HalfOracleEngine
    from scripts.pbs_half_exact_search import ExactHalfBroadEngine
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_compact_runtime import SharedMassTree
    from tests.test_pbs_simple_leaves import tiny
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    torch.manual_seed(416);x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=2,shared_calls=True)
        short=HalfOracleEngine(tree,net,2,graph=False)
        broad=ExactHalfBroadEngine(tree,net,2,graph=False,stable_numerics=True)
        r=short.run(x,y,64);b=broad.run(x,y,64,values=True)
        for s in (0,1):torch.testing.assert_close(r['values'][s],b['values'][s],atol=1e-5,rtol=1e-5)


def test_four_ply_exact_oracle_value_matches_explicit_half_game():
    from scripts.pbs_half_exact_search import ExactHalfBroadEngine
    from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
    from scripts.pbs_half_call_baseline import HalfCallValue
    from scripts.pbs_compact_runtime import SharedMassTree
    from tests.test_pbs_simple_leaves import tiny
    d,t,c=tiny()
    t=(torch.rand(3,3,8)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=HalfCallValue(d,t,c,width=16)
    torch.manual_seed(317);x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=4,shared_calls=True)
        assert len(tree.boundary)>0
        e=ExactHalfBroadEngine(tree,net,2,graph=False,stable_numerics=True)
        r=e.run(x,y,32,values=True);p=tree.normalize_strategy(e.sums[0])
        fulltree=HalfExtensionTree(d,t,0,actor,free_depth=4)
        full=extend_half_policy(fulltree,tree,p,x,y,net.call_payoff)
        actual=fulltree.evaluate(full,x,y)
        for s in (0,1):torch.testing.assert_close(r['values'][s],actual['values'][s],atol=2e-6,rtol=2e-6)
