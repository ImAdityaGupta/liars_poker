import torch
from scripts.pbs18_core import Tree,ValueNet,game18,normalize
from scripts.run_pbs18_iterative import broad_ranges,Collector

torch.set_num_threads(1)


def test_per_root_sampled_iterates_and_observer_do_not_change_solve():
    torch.manual_seed(190);d,t,_=game18();tree=Tree(d,t,14,0)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand(3,10));draws=[1,4,9];seen=[]
    plain=tree.solve(x,y,updates=9,graph=False)
    sampled=tree.solve(x,y,updates=9,graph=False,sample_iterations=draws,
                       observer=lambda it,p,r:seen.append(it),observe_every=3)
    assert seen==[3,6,9]
    torch.testing.assert_close(plain['policy'],sampled['policy'])
    for j,it in enumerate(draws):
        serial=tree.solve(x[j:j+1],y[j:j+1],updates=9,graph=False,sample_iteration=it)
        torch.testing.assert_close(sampled['sampled_policy'][j],serial['sampled_policy'][0],rtol=2e-5,atol=2e-6)


def test_teacher_handwise_br_and_gap_identity():
    torch.manual_seed(191);d,t,_=game18();tree=Tree(d,t,13,1)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand(3,10));x[0,0]=0;x=normalize(x)
    ev=tree.solve(x,y,updates=32,graph=False)
    m=[normalize(x*(y@d.T)),normalize(y*(x@d))]
    for s in (0,1):
        assert float((ev['br_values'][s]-ev['values'][s]).min())>=-2e-6
    signed_gap=sum((m[s]*ev['br_values'][s]).sum(1) for s in (0,1))
    # Independently normalizing hand values changes FP32 cancellation near zero;
    # 3e-5 percentage points corresponds to 6e-7 in signed utility.
    torch.testing.assert_close(50*signed_gap,ev['gap_percent'],atol=3e-5,rtol=1e-4)


def test_collection_limits_deduplication_and_random_ranges():
    x,y=broad_ranges(16,193)
    torch.testing.assert_close(x.sum(1),torch.ones(16))
    assert bool((x>=0).all()) and bool((y>=0).all())
    d,t,_=game18();tree=Tree(d,t,12,0,depth=2);collector=Collector(per_source=8)
    r=tree.reaches(tree.uniform.expand(16,-1,-1),x,y)
    assert collector.wants(tree)
    collector.observe(tree,r,1)
    assert not collector.wants(tree)
    before=sum(len(v[0]) for parts in collector.rows.values() for v in parts)
    collector.observe(tree,r,2)
    assert sum(len(v[0]) for parts in collector.rows.values() for v in parts)==before
    collector.new_source();assert collector.wants(tree)


def test_policy_only_solve_preserves_sampled_policy_and_collected_ranges():
    d,t,c=game18();torch.manual_seed(409)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand(3,10))
    net=ValueNet(d,t,c,width=32,residual=True)
    for depth in (None,2):
        tree=Tree(d,t,13,1,depth=depth);model=net if depth else None
        traces=[[],[]];outputs=[]
        for index,fast in enumerate((False,True)):
            outputs.append(tree.solve(x,y,updates=9,model=model,graph=False,sample_iterations=[1,4,9],
                observer=lambda it,p,r:traces[index].append([z.clone() for z in r]),observe_every=3,
                compute_values=not fast,evaluate_result=not fast))
        torch.testing.assert_close(outputs[0]['policy'],outputs[1]['policy'],atol=0,rtol=0)
        torch.testing.assert_close(outputs[0]['sampled_policy'],outputs[1]['sampled_policy'],atol=0,rtol=0)
        for before,after in zip(traces[0],traces[1]):
            for a,b in zip(before,after):torch.testing.assert_close(a,b,atol=0,rtol=0)
