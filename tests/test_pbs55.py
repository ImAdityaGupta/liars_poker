import torch
from scripts.pbs55_runtime import game55, SPEC, TargetEngine, TrainingSearch
from scripts.pbs30_runtime import Engine, new_model
from scripts.pbs18_core import game18, Tree
from scripts.pbs_claim_order_collection import collect

def test_game55_deals_and_terminal_truth():
    from liars_poker.env import rules_for_spec
    d,t,c=game55();assert d.shape==(246,246)
    torch.testing.assert_close(d.sum(),torch.tensor(1.));torch.testing.assert_close(d,d.T)
    assert not bool(d[(c[:,None]+c[None]>4).any(2)].any())
    rules=rules_for_spec(SPEC)
    for i,j in ((0,245),(23,98),(120,230)):
        counts=[0]+(c[i]+c[j]).long().tolist()
        assert t[i,j].bool().tolist()==[rules.claim_holds(k,counts) for k in range(69)]

def test_removing_policy_average_preserves_targets_and_iterates():
    torch.set_num_threads(1);torch.manual_seed(43)
    d,t,c=game18();net=new_model(d,t,c,width=16)
    torch.nn.init.normal_(net.trunk[-1].weight,std=.01)
    tree=Tree(d,t,8,0,depth=2);x=torch.rand(3,10);y=torch.rand(3,10)
    x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    ref=Engine(tree,net,3,True,False).run(x,y,32,torch.tensor([1,17,32]),True)
    got=TargetEngine(tree,net,3,True,False).run(x,y,32,torch.tensor([1,17,32]),True)
    for key in ('sampled_policy','trace'):torch.testing.assert_close(ref[key],got[key],rtol=0,atol=0)
    for a,b in zip(ref['values'],got['values']):torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_collection_topology_and_multiplicity():
    torch.set_num_threads(1);torch.manual_seed(32)
    d,t,c=game18();net=new_model(d,t,c,width=16)
    search=TrainingSearch(d,t,net,canonical_batch=4,graph=False);logs=[]
    data,stats=collect(search,64,8,lambda **kw:logs.append(kw))
    groups=[(r['last'],r['actor']) for r in logs if r['kind']=='collection_group']
    assert groups==sorted(set(groups))
    assert len(data['x'])==stats['targets']==1+sum(r['roots'] for r in logs if r['kind']=='collection_group')
    assert data['count'][0]==64 and bool((data['count'][1:]==1).all())
    assert bool(torch.isfinite(data['v0']).all()) and bool(torch.isfinite(data['v1']).all())
