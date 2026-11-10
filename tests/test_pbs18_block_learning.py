import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_block_learning import advance_block,collect,split_mask
from scripts.pbs18_search_audit import block_policy


def test_sampled_public_paths_and_beliefs_match_correlated_deal():
    torch.set_num_threads(1);torch.manual_seed(507)
    d,t,_=game18();tree=Tree(d,t[:,:,:5],-1,0,depth=2)
    pi=tree.normalize_strategy(torch.rand_like(tree.uniform)+.02)
    x=normalize(torch.rand(1,10));y=normalize(torch.rand(1,10));n=20000
    r=tree.reaches(pi,x,y)
    got=advance_block(tree,pi.expand(n,-1,-1),x.expand(n,-1),y.expand(n,-1),0)
    for seat,key in ((0,'x'),(1,'y')):
        torch.testing.assert_close(got[key],normalize(r[seat][0,got['nodes']]),atol=2e-6,rtol=2e-5)
    root_mass=(x*(y@d.T)).sum()
    for node in tree.boundary.tolist():
        expected=float((r[0][0,node]*(r[1][0,node]@d.T)).sum()/root_mass)
        observed=float((got['nodes']==node).sum())/n
        assert abs(observed-expected)<.012
    assert got['fallbacks']==0


def test_terminal_targets_are_averaged_iterate_values():
    torch.set_num_threads(1);torch.manual_seed(508)
    d,t,_=game18();tree=Tree(d,t,15,0,depth=2)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10));total=[torch.zeros_like(x),torch.zeros_like(y)]
    def observe(it,p,r):
        v,_=tree.backup(p,r)
        for seat,mass in enumerate((y@d.T,x@d)):total[seat].add_(it*v[seat][:,0]/mass)
    got=tree.solve(x,y,updates=8,graph=False,compute_values=True,evaluate_result=False,
                   return_iterate_values=True,observer=observe,observe_every=1)
    for s in (0,1):torch.testing.assert_close(got['values'][s],total[s]/36)


def test_collection_never_expands_a_terminal_teacher(monkeypatch):
    torch.set_num_threads(1);torch.manual_seed(509);d,t,_=game18();calls=[]
    original=Tree.solve
    def inspect(self,x,y,**kw):
        calls.append((self.last,self.depth,len(self.boundary),kw['model'] is not None))
        assert self.depth<=2
        if self.remaining>2:assert len(self.boundary) and kw['model'] is not None
        return original(self,x,y,**kw)
    monkeypatch.setattr(Tree,'solve',inspect)
    def zero(last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
    data,summary=collect(zero,d,t,episodes=128,updates=4,batch=64)
    assert sum(last==-1 for last,_,_,_ in calls)==1
    assert data['count'][0]==128 and len(data['x'])>1
    assert torch.isfinite(data['v0']).all() and summary['stages']<=10
    copied={k:torch.cat((v,v)) for k,v in data.items()}
    mask=split_mask(copied);n=len(data['last'])
    assert torch.equal(mask[:n],mask[n:])


def test_unsmoothed_block_uses_selected_terminal_iterate(monkeypatch):
    torch.set_num_threads(1);d,t,_=game18();tree=Tree(d,t,15,0,depth=2);root=d.new_full((1,10),.1)
    selected=[];original=Tree.solve
    def capture(self,x,y,**kw):
        assert kw['sample_iterations'] is not None
        result=original(self,x,y,**kw);selected.append(result['sampled_policy'].clone());return result
    monkeypatch.setattr(Tree,'solve',capture)
    got=block_policy(tree,None,root,root,updates=8,depth=2,exact_tail=0,
                     terminal_average=False,action_smoothing=0,mode='sample')
    torch.testing.assert_close(got,selected[0],atol=0,rtol=0)
