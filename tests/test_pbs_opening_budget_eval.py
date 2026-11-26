"""A shared CFR prefix must reproduce independently stopped policies and beliefs."""
import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_broad_avg import BroadSearch,BroadAvgEngine
from scripts.pbs_broad_eval import evaluate_broad


@torch.no_grad()
def test_shared_opening_budgets_match_independent_evaluations():
    torch.set_num_threads(1);torch.manual_seed(1921)
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval()
    net.trunk[-1].weight.normal_(0,.025)
    # Small public tree, actual blockers and nonzero belief-dependent residuals.
    t=t[:,:,:7]
    class Opponent:
        tag='fixed'
        def tensor_probabilities(self,histories,actor):
            p=d.new_zeros((len(histories),len(d),8))
            for i,h in enumerate(histories):
                last=h.bit_length()-1
                p[i,:,0]=.1 if last>=0 else 0
                for a in range(last+2,8):p[i,:,a]=torch.exp(torch.tensor(-.6*(a-last)))
            return p/p.sum(2,keepdim=True)
    class SmallSearch(BroadSearch):
        def solve(self,last,actor,x,y,updates,draws=None,values=True,**kw):
            return BroadAvgEngine(self.tree(last,actor),self.net,len(x),refresh=4).run(x,y,updates,draws,values)
    def engine():return SmallSearch(d,t,net,opening_updates=9,deep_updates=4,refresh=4,deep_graph=False)
    budgets=[2,5,9];op=Opponent();log=lambda **kw:None
    combined=evaluate_broad(engine(),[op]*3,48,log,updates=4,seed=815,controls=False,
        opening_budgets=budgets,paired_opponents=True)
    for budget,record in zip(budgets,combined['comparisons']):
        single=evaluate_broad(engine(),op,48,log,updates=4,seed=815,controls=False,opening_budgets=[budget])
        torch.testing.assert_close(torch.tensor(record['scores']),torch.tensor(single['scores']),atol=1e-6,rtol=1e-6)
        assert record['opening_updates']==budget


def test_opening_budget_cannot_silently_cap():
    import pytest
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval()
    engine=BroadSearch(d,t,net,opening_updates=2,deep_graph=False)
    with pytest.raises(AssertionError,match='capped'):
        evaluate_broad(engine,object(),2,lambda **kw:None,opening_budgets=[3])
