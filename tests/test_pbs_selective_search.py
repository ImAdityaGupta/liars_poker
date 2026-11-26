import torch
from itertools import combinations
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_selective_search import ForestTree,choose_extensions
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_broad_collection import advance


@torch.no_grad()
def test_forest_is_independent_solves():
    torch.set_num_threads(1);torch.manual_seed(317)
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval();net.trunk[-1].weight.normal_(0,.02)
    last=10;selected=[{3,5},{6,12}];histories=[(1<<2)|(1<<10),(1<<4)|(1<<10)]
    x=torch.rand(2,len(d));x/=x.sum(1,keepdim=True);y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    for actor in (0,1):
        tree=ForestTree(d,t,last,actor,histories,selected)
        engine=BroadAvgEngine(tree,net,1,refresh=1)
        together=engine.run(x[None],y[None],12,draws=torch.tensor([[4,9]]),trace=True)
        for row in range(2):
            single=ForestTree(d,t,last,actor,[histories[row]],[selected[row]])
            got=BroadAvgEngine(single,net,1,refresh=1).run(x[row:row+1][None],y[row:row+1][None],12,
                draws=torch.tensor([[4 if row==0 else 9]]),trace=True)
            edges=tree.edge_root==row
            torch.testing.assert_close(together['trace'][:,:,edges],got['trace'],atol=1e-5,rtol=1e-4)
            torch.testing.assert_close(together['belief_trace'][:,:,edges],got['belief_trace'],atol=1e-5,rtol=1e-4)
            for s in (0,1):torch.testing.assert_close(together['values'][s][:,row:row+1],got['values'][s],atol=1e-6,rtol=1e-4)


@torch.no_grad()
def test_full_extension_equals_uniform_four_ply():
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval();last=12
    all_pairs={sum(1<<i for i in p) for p in combinations(range(5),2)}
    forest=ForestTree(d,t,last,0,[1<<12],[all_pairs]);uniform=SharedMassTree(d,t,last,0,depth=4,shared_calls=True)
    assert forest.masks==uniform.masks
    for key in ('parent','child','column','lasts','actors','boundary','degrees','offsets'):
        torch.testing.assert_close(getattr(forest,key),getattr(uniform,key))
    x=d.new_full((1,len(d)),1/len(d))
    a=BroadAvgEngine(forest,net,1).run(x[None],x[None],8,draws=torch.tensor([[5]]))
    b=BroadAvgEngine(uniform,net,1).run(x,x,8,draws=torch.tensor([5]))
    torch.testing.assert_close(a['sampled_policy'],b['sampled_policy'])
    for s in (0,1):torch.testing.assert_close(a['values'][s][:,0],b['values'][s])


@torch.no_grad()
def test_forest_handoff_history_and_average_ranges():
    d,t,c=game18();last=8;hist=[(1<<1)|(1<<8),(1<<2)|(1<<8)]
    tree=ForestTree(d,t,last,0,hist,[{3},{6}]);x=d.new_full((2,len(d)),1/len(d));y=x.clone()
    # Almost never call; traverse both short and long branches.
    weight=torch.where(tree.column==0,1e-8,1.)[None,:,None].expand(1,-1,len(d))
    p=tree.normalize_strategy(weight);b=tree.normalize_strategy(torch.rand_like(p))
    torch.manual_seed(23);got=advance(tree,p,x,y,b)
    reaches=tree.reaches(b,x[None],y[None])
    from scripts.pbs18_value_v2 import valid_range
    for seat,key in enumerate(('x','y')):
        torch.testing.assert_close(got[key],valid_range(reaches[seat][0,got['nodes']]))
    for i,node in enumerate(got['nodes'].tolist()):
        h=int(got['history_lo'][i])|(int(got['history_hi'][i])<<62)
        assert h==tree.full_masks[node] and h.bit_length()-1==int(got['last'][i])
