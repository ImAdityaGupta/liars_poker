import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_search_audit import block_policy
from scripts.run_pbs18 import repeated_policy


def test_sampled_receding_handoff_uses_selected_policy_beliefs(monkeypatch):
    """A deterministic fake solver exposes whether the next solve receives
    selected-iterate reaches or incorrectly receives average-policy reaches."""
    torch.set_num_threads(1)
    d,t,_=game18();tree=Tree(d,t,12,0)
    x=torch.full((1,10),.1);y=x.clone();calls=[]
    def fake_solve(self,xx,yy,**kwargs):
        average=self.uniform.expand(len(xx),-1,-1).clone()
        weights=average.clone()
        # Make the selected root strategy hand-dependent and unlike average.
        root=(self.parent==0).nonzero().flatten()
        weights[:,root[0]]=torch.arange(1,11,dtype=xx.dtype)
        chosen=self.normalize_strategy(weights)
        calls.append((self.last,xx.clone(),yy.clone(),chosen.clone(),self))
        return dict(policy=average,sampled_policy=chosen)
    monkeypatch.setattr(Tree,'solve',fake_solve)
    got=block_policy(tree,None,x,y,updates=8,depth=2,exact_tail=0,
                     terminal_average=False,mode='sample',replan_every=1,batch=1000)
    first=calls[0];small=first[4]
    root=(small.parent==0).nonzero().flatten()
    deployed=.9999*first[3][:,root]+.0001*small.uniform[:,root]
    global_root=(tree.parent==0).nonzero().flatten()
    torch.testing.assert_close(got[:,global_root],deployed)
    # First nonterminal raised child has last=13. Its incoming P1 likelihoods
    # must include the hand-dependent selected action, plus declared smoothing.
    local_edge=((small.parent==0)&(small.child>=0)).nonzero().flatten()[0]
    action_index=int((root==local_edge).nonzero()[0])
    child=next(call for call in calls[1:] if call[0]==13)
    torch.testing.assert_close(child[1][0],normalize(x*deployed[:,action_index])[0])
    torch.testing.assert_close(child[2][0],y[0])
    assert not torch.allclose(child[1][0],x[0])
    torch.testing.assert_close(tree.normalize_strategy(got),got)


def test_replan_each_action_matches_original_repeated_policy():
    torch.set_num_threads(1);torch.manual_seed(554)
    d,t,_=game18();tree=Tree(d,t,12,0)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand_like(x))
    def zero(last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
    expected=repeated_policy(tree,zero,x,y,updates=12,depth=2,exact_tail=2,batch=8)
    got=block_policy(tree,zero,x,y,updates=12,depth=2,exact_tail=2,mode='average',
                     replan_every=1,batch=8)
    torch.testing.assert_close(got,expected,atol=1e-6,rtol=1e-5)


def test_receding_search_preserves_opening_and_normalizes_all_rows():
    torch.set_num_threads(1);torch.manual_seed(555)
    d,t,_=game18();tree=Tree(d,t,11,0);small=Tree(d,t,11,0,depth=4)
    x=normalize(torch.rand(1,10));y=normalize(torch.rand_like(x))
    def zero(last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
    direct=small.solve(x,y,updates=12,model=zero,graph=False,compute_values=False,evaluate_result=False)['policy']
    got=block_policy(tree,zero,x,y,updates=12,depth=4,exact_tail=2,mode='average',
                     replan_every=1,max_local_nodes=100)
    root=(tree.parent==0).nonzero().flatten();local=(small.parent==0).nonzero().flatten()
    torch.testing.assert_close(got[:,root],.9999*direct[:,local]+.0001*small.uniform[:,local])
    torch.testing.assert_close(tree.normalize_strategy(got),got)


def test_full_terminal_block_is_same_policy_as_direct_solve():
    torch.set_num_threads(1);torch.manual_seed(551)
    d,t,_=game18();tree=Tree(d,t,12,1)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
    direct=tree.solve(x,y,updates=20,graph=False)['policy']
    got=block_policy(tree,None,x,y,updates=20,exact_tail=10)
    torch.testing.assert_close(got,.9999*direct+.0001*tree.uniform,atol=1e-6,rtol=1e-5)


def test_block_mapping_and_batch_independence():
    torch.set_num_threads(1);torch.manual_seed(552)
    d,t,_=game18();tree=Tree(d,t,11,0)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
    def zero(last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
    got=block_policy(tree,zero,x,y,updates=8,exact_tail=2,mode='average')
    torch.testing.assert_close(tree.normalize_strategy(got),got)
    for i in range(2):
        one=block_policy(tree,zero,x[i:i+1],y[i:i+1],updates=8,exact_tail=2,mode='average')
        # CPU batched matmul changes rounding near tied CFR regrets.
        torch.testing.assert_close(got[i],one[0],atol=1e-4,rtol=5e-4)
        a=tree.evaluate(got[i:i+1],x[i:i+1],y[i:i+1])
        b=tree.evaluate(one,x[i:i+1],y[i:i+1])
        torch.testing.assert_close(a['gap_percent'],b['gap_percent'],atol=1e-4,rtol=1e-5)


def test_supplied_opening_block_is_preserved_for_each_private_seed():
    torch.set_num_threads(1);torch.manual_seed(553)
    d,t,_=game18();tree=Tree(d,t,12,0);small=Tree(d,t,12,0,depth=2)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand_like(x))
    initial=small.normalize_strategy(torch.rand(3,small.e,10))
    got=block_policy(tree,None,x,y,updates=8,depth=2,exact_tail=3,mode='average',initial_block=initial)
    lookup={m:i for i,m in enumerate(tree.masks)}
    nodes=torch.tensor([lookup[m] for m in small.masks])
    edges=tree.offsets[nodes[small.parent]]+torch.arange(small.e)-small.offsets[small.parent]
    torch.testing.assert_close(got[:,edges],.9999*initial+.0001*small.uniform,atol=0,rtol=0)
