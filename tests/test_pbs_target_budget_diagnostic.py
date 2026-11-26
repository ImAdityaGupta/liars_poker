import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_seat_search import AvgEngine
from scripts.pbs_target_budget_diagnostic import solve_summary, select_panel


@torch.no_grad()
def test_diagnostic_extracts_production_targets_and_consistent_root_action_values():
    torch.set_num_threads(1); torch.manual_seed(713)
    d,t,c=game18(); net=SeatValue(d,t,c,width=32).eval()
    net.trunk[-1].weight.normal_(0,.015)
    x=torch.rand(2,len(d)); y=torch.rand_like(x)
    x[0,:3]=0; y[1,4:7]=0
    x/=x.sum(1,keepdim=True); y/=y.sum(1,keepdim=True)
    for actor in (0,1):
        for dep in (2,3,4):
            tree=SharedMassTree(d,t,11,actor,depth=dep,shared_calls=True)
            def make():
                return BroadAvgEngine(tree,net,2,refresh=4) if dep>2 else AvgEngine(tree,net,2,graph=False,refresh=4)
            reference=make().run(x,y,16,trace=True)
            engine=make(); got=solve_summary(engine,x,y,16,dep>2)
            torch.testing.assert_close(got['values'],torch.stack(reference['values'],1))
            edges=tree.levels[0]['edges']
            expected=reference['belief_trace'][-1] if dep>2 else reference['belief_trace'].reshape(16,2,tree.e,tree.h)[-1]
            torch.testing.assert_close(got['policy'],expected[:,edges])
            torch.testing.assert_close((got['policy']*got['q']).sum(1),got['values'][:,actor],atol=2e-6,rtol=2e-5)
            solve_summary(engine,x,y,8,dep>2)
            repeated=solve_summary(engine,x,y,16,dep>2)
            for key in ('values','policy','q'):torch.testing.assert_close(repeated[key],got[key])


def test_panel_is_unique_held_out_and_partitions_without_actor_fabrication():
    pairs=[(q,a) for q in (4,12,20,25,32,44,49,53,58,61,64,67) for a in (0,1)]
    last=torch.tensor([q for q,a in pairs for _ in range(32)])
    actor=torch.tensor([a for q,a in pairs for _ in range(32)])
    data=dict(last=last,actor=actor,validation=torch.arange(len(last))%2==0)
    ix,groups=select_panel(data)
    assert len(ix)==len(ix.unique())==256 and bool(data['validation'][ix].all())
    ix2,groups2=select_panel(data)
    assert torch.equal(ix,ix2) and groups==groups2
    assert sorted(r for g in groups for r in g['rows'])==list(range(256))
    assert {g['shard'] for g in groups}=={0,1}
    for g in groups:
        assert bool((last[ix[g['rows']]]==g['last']).all())
        assert bool((actor[ix[g['rows']]]==g['actor']).all())
