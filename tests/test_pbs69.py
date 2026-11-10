import numpy as np
import torch
from scripts.pbs69_runtime import game69
from scripts.pbs18_core import Tree
from scripts.pbs30_range_eval import evaluate_ranges

def test_game69_weights_and_claims():
    from liars_poker.env import rules_for_spec
    from liars_poker.training.cfr_plus_69 import SPEC
    d,t,c=game69();torch.testing.assert_close(d.sum(),torch.tensor(1.))
    torch.testing.assert_close(d,d.T)
    assert bool((d[(c[:,None]+c[None]>4).any(2)]==0).all())
    rules=rules_for_spec(SPEC)
    for i,j in ((0,0),(10,93),(125,50)):
        counts=[0]+(c[i]+c[j]).long().tolist()
        assert t[i,j].bool().tolist()==[rules.claim_holds(k,counts) for k in range(69)]

def test_range_evaluation_preserves_history_above_bit63():
    d,t,c=game69()
    class Search:
        def __init__(self):self.d=d;self.t=t;self.trees={}
        def tree(self,last,actor):
            if (last,actor) not in self.trees:self.trees[last,actor]=Tree(d,t,last,actor,depth=2)
            return self.trees[last,actor]
        def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False):
            tree=self.tree(last,actor);p=tree.uniform.expand(len(x),-1,-1).clone()
            if last==-1:
                opening=tree.parent==0;p[:,opening]=0
                edge=((tree.parent==0)&(tree.column==69)).nonzero().flatten()
                p[:,edge]=1
            return dict(trace=p.repeat(updates,1,1) if trace else None,sampled_policy=p)
    class Opponent:
        def probabilities(self,histories,actor):
            out=[]
            for hid in histories:
                p=np.zeros((126,70),np.float32)
                if hid:
                    assert hid==1<<68
                    p[:,0]=1
                else:p[:,69]=1
                out.append(p)
            return out
    result=evaluate_ranges(Search(),2,1,4,60,lambda **kw:None,batch=4,opponent='fixed',fixed_opponent=Opponent())
    expected=float((d.double()/d.double().sum()*t[:,:,-1]).sum())
    assert result['complete']
    np.testing.assert_allclose([s['win_percent']/100 for s in result['seats']],[expected,1-expected],atol=1e-10)
    from scripts.pbs69_pool_eval import evaluate_pool
    pooled=evaluate_pool(Search(),Opponent(),4,lambda **kw:None,updates=2,controls=False)
    np.testing.assert_allclose([s['win_percent']/100 for s in pooled['seats']],[expected,1-expected],atol=1e-10)
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    ordered=evaluate_claim_order(Search(),Opponent(),4,lambda **kw:None,updates=2,controls=False)
    np.testing.assert_allclose([s['win_percent']/100 for s in ordered['seats']],[expected,1-expected],atol=1e-10)
