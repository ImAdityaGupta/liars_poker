"""Audit deployment boundaries without relying on the learned model's accuracy."""
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_search_audit import block_policy


def test_terminal_average_is_retained_by_block_but_replaced_by_receding(monkeypatch):
    torch.set_num_threads(1)
    d,t,_=game18();tree=Tree(d,t,14,0);x=torch.full((1,10),.1)
    calls=[];policies=[]
    def fake(self,xx,yy,**kwargs):
        calls.append((self.last,len(self.boundary),kwargs['sample_iterations']))
        # Genuine finite terminal solves, not neural substitutes.
        result=original(self,xx,yy,**kwargs)
        policies.append(result['policy'].clone())
        return result
    original=Tree.solve
    monkeypatch.setattr(Tree,'solve',fake)
    block=block_policy(tree,None,x,x,depth=4,updates=8,mode='sample')
    assert len(calls)==1 and calls[0][:2]==(14,0) and calls[0][2] is None
    torch.testing.assert_close(block,.9999*policies[0]+.0001*tree.uniform)
    calls.clear()
    block_policy(tree,None,x,x,depth=4,updates=8,mode='sample',replan_every=1)
    assert len(calls)>1
    assert all(boundary==0 and sampled is None for _,boundary,sampled in calls)


def test_sampled_block_copies_all_interior_actions_of_selected_iterate(monkeypatch):
    torch.set_num_threads(1)
    d,t,_=game18();tree=Tree(d,t,12,0);x=torch.full((1,10),.1)
    saved=[]
    def fake(self,xx,yy,**kwargs):
        avg=self.uniform.expand(len(xx),-1,-1).clone()
        chosen=avg.clone()
        # Distinct legal selected policy throughout the interior.
        chosen[:,self.offsets]=3
        chosen=self.normalize_strategy(chosen)
        if self.last==12:saved.append((self,chosen.clone()))
        return dict(policy=avg,sampled_policy=chosen)
    monkeypatch.setattr(Tree,'solve',fake)
    result=block_policy(tree,None,x,x,depth=2,exact_tail=0,updates=8,
                        mode='sample',terminal_average=False)
    small,chosen=saved[0]
    lookup={m:i for i,m in enumerate(tree.masks)}
    nodes=torch.tensor([lookup[m] for m in small.masks])
    edges=tree.offsets[nodes[small.parent]]+torch.arange(small.e)-small.offsets[small.parent]
    torch.testing.assert_close(result[:,edges],.9999*chosen+.0001*small.uniform)
