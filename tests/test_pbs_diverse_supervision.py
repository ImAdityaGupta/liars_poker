import torch
from scripts.pbs_diverse_supervision import query_plan,label_diverse
from scripts.pbs55_query_learning import subset
from tests.test_pbs_protected_supervision import fake_rows


def rows():
    q=fake_rows(240)
    q['last']=torch.arange(240)//40+10;q['actor'].zero_()
    q['query_kind']=torch.arange(240)%2
    q['query_ply'].fill_(4)
    return q


def test_plan_visits_every_key_before_repeats_and_preserves_rng():
    q=rows();rng=torch.get_rng_state().clone()
    plan=query_plan(q,torch.arange(240),41,lambda last:16)
    assert torch.equal(rng,torch.get_rng_state())
    assert len({key for key,_,_ in plan[:6]})==6
    assert all(wave==0 and len(ix)==2 for _,ix,wave in plan[:6])
    for _,ix,_ in plan[:6]:assert set(q['query_kind'][ix].tolist())=={0,1}
    all_ids=torch.cat([ix for _,ix,_ in plan]);assert sorted(all_ids.tolist())==list(range(240))
    second=query_plan(q,torch.arange(240),41,lambda last:16)
    assert all(k==kk and w==ww and torch.equal(i,ii) for (k,i,w),(kk,ii,ww) in zip(plan,second))


def test_short_budget_buys_breadth_and_never_modifies_query_values():
    q=rows();ticks=[0.]
    class Teacher:
        def batch(self,last):return 16
        def solve(self,data,ids):
            ticks[0]+=len(ids)
            result=subset(data,ids);result['teacher_kind']=torch.full((len(ids),),2)
            result['terminal_gap_percent']=torch.full((len(ids),),float('nan'))
            return result,float(len(ids))
    teacher=Teacher()
    # Opening's half of 24 seconds covers six two-row keys, not a 16-row
    # batch from one randomly chosen key.
    got,stats=label_diverse(teacher,q,lambda **kw:None,seconds=24,max_rows=100,
        seed=41,clock=lambda:ticks[0])
    assert stats['rows']==12 and stats['allocations'][0]['distinct_keys']==6
    assert stats['allocations'][0]['largest_key_share']==1/6
    assert torch.equal(got['x'],torch.full((12,2),.5))
    assert bool((got['query_ply']==4).all())
