import torch
from scripts.pbs_half_four import FourPlyHalfSearch,SingleGraphHalfEngine
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_exact_search import ExactHalfBroadEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_core import normalize
from tests.test_pbs_simple_leaves import tiny


def test_four_ply_schedule_and_current_average_update_unchanged():
    torch.set_num_threads(1);d,t,c=tiny()
    t=(torch.rand(3,3,8)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=HalfCallValue(d,t,c,width=16);search=FourPlyHalfSearch(d,t,net,terminal_cutoff=2)
    assert search.depth(-1)==4 and search.depth(0)==4 and search.depth(4)==4
    assert search.terminal(5) and not search.terminal(4)
    x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=4,shared_calls=True)
        a=ExactHalfBroadEngine(tree,net,2,graph=False,stable_numerics=True)
        b=SingleGraphHalfEngine(tree,net,2,graph=False,stable_numerics=True)
        draws=torch.tensor([7,23]);ra=a.run(x,y,32,draws,values=True);rb=b.run(x,y,32,draws,values=True)
        for key in ('sampled_policy','belief_policy'):
            torch.testing.assert_close(ra[key],rb[key],atol=0,rtol=0)
        for seat in (0,1):torch.testing.assert_close(ra['values'][seat],rb['values'][seat],atol=0,rtol=0)


def test_evaluator_plays_all_four_actions_before_resolving():
    from scripts.pbs_call_depth import CallTree
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    torch.set_num_threads(1);d,t,_=tiny()
    t=torch.cat((t,t[:,:,:1]),2);k=t.shape[-1]
    class Search:
        def __init__(self):self.d=d;self.t=t;self.trees={};self.histories=[];self.calls=[]
        def tree(self,last,actor):
            key=last,actor
            if key not in self.trees:self.trees[key]=CallTree(d,t,last,actor,4)
            return self.trees[key]
        def budget(self,last,n):return n
        def set_histories(self,hs):self.histories=hs
        def policy(self,tree):
            p=torch.zeros_like(tree.uniform)
            for node,last in enumerate(tree.lasts.tolist()):
                column=last+2 if last<k-1 else 0
                ids=torch.where((tree.parent==node)&(tree.column==column))[0]
                p[:,ids]=1
            return p
        def stream_opening(self,draws,updates,callback,**kw):
            p=self.policy(self.tree(-1,0));callback(torch.arange(len(draws)),p,p)
        def stream_blocks(self,last,actor,x,y,updates,draws,callback):
            self.calls.extend(int(h).bit_count() for h in self.histories)
            assert all(int(h).bit_count()%4==0 for h in self.histories)
            p=self.policy(self.tree(last,actor)).expand(len(x),-1,-1);callback(0,len(x),p,p)
    class Opponent:
        tag='smallest_raise'
        def tensor_probabilities(self,hs,actor):
            p=torch.zeros(len(hs),len(d),k+1)
            for i,h in enumerate(hs):
                last=int(h).bit_length()-1;p[i,:,last+2 if last<k-1 else 0]=1
            return p
    search=Search();r=evaluate_claim_order(search,Opponent(),2,lambda **kw:None,updates=8,controls=False)
    assert r['complete'] and search.calls==[4]*4
