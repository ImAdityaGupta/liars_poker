import torch
from tests.test_pbs_sog import toy
from scripts.pbs_sog import Solution, PolicyBlock
from scripts.pbs_sog_opening_cache import OpeningBlock
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_gsg_search import GSGTree


@torch.no_grad()
def test_compact_opening_preserves_played_rows_and_handoff_summaries():
    torch.set_num_threads(1)
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.prepare()
    e=FastExplicitChoiceEngine(GSGTree(3,-1,0,'cpu',4),d,t,net=net,graph=False)
    e.configure(x,y);e.advance(64)
    q=Solution(e,0,None);q.metrics={}
    for seat in (0,1):
        a,b=PolicyBlock(q,seat),OpeningBlock(q,seat)
        for h in b.row_table:
            torch.testing.assert_close(a.rows(h),b.rows(h),rtol=0,atol=0)
        for h in b.summaries:
            u,v=a.summary(h,'cpu'),b.summary(h,'cpu')
            torch.testing.assert_close(u.own,v.own)
            torch.testing.assert_close(u.opponent_value,v.opponent_value)


def test_growth_cost_really_excludes_low_claim_frontiers_at_2048_edges():
    from scripts.pbs_gsg_search import select_growth
    torch.set_num_threads(1)
    base=GSGTree(69,-1,0,'cpu',2)
    for last,cost in ((1,2412),(5,2142),(6,2077),(7,2013)):
        mask=1|(1<<last)
        expanded=GSGTree(69,-1,0,'cpu',2,[mask])
        assert expanded.e-base.e==cost
        scores=torch.zeros(1,len(base.boundary))
        pos=next(i for i,n in enumerate(base.boundary.tolist()) if base.masks[n]==mask)
        scores[0,pos]=1
        selected,used,_=select_growth(base,scores,torch.zeros_like(scores),2048,8,share=0)
        assert selected==([] if cost>2048 else [mask])
