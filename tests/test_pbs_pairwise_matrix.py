"""Independent reference for private blocks, asynchronous boundaries and scoring."""
import numpy as np
import torch
from scripts.pbs18_core import game18
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_pairwise_search_eval import evaluate_search_pair,opening_blocks,extract_block
from scripts.pbs_broad_eval import evaluate_broad
from scripts.pbs30_range_eval import condition_action,action_marginal


class ToySearch:
    supports_selected_traces=True
    def __init__(self,d,t,depth,tag):self.d=d;self.t=t;self.depth=depth;self.tag=tag;self.trees={}
    def tree(self,last,actor):
        key=last,actor
        if key not in self.trees:self.trees[key]=SharedMassTree(self.d,self.t,last,actor,depth=self.depth,shared_calls=True)
        return self.trees[key]
    def budget(self,last,updates):return updates
    def batch(self,last,actor):return 7
    def clear(self):pass
    def profiles(self,tree,x,y,it):
        # Current and average differ, both depend on input beliefs and hands.
        hand=torch.arange(len(self.d))[None,None,:]
        col=tree.column[None,:,None];rr=(x+2*y)[:,None,:]
        w=(.05+((col+hand+it+self.tag)%7)/7)*(1+rr*(1+col%3)*11)
        w=torch.where(col==0,w*.13,w)
        avg=(.1+((2*col+hand+it+2*self.tag)%9)/9)*(1+rr*(1+col%4)*7)
        return tree.normalize_strategy(w),tree.normalize_strategy(avg)
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,trace_draws=None):
        tree=self.tree(last,actor)
        if trace:
            pairs=[self.profiles(tree,x,y,it) for it in (trace_draws or range(1,updates+1))]
            return dict(trace=torch.cat([p for p,b in pairs]),belief_trace=torch.cat([b for p,b in pairs]))
        pairs=[self.profiles(tree,x[i:i+1],y[i:i+1],int(draws[i])) for i in range(len(x))]
        return dict(sampled_policy=torch.cat([p for p,b in pairs]),belief_policy=torch.cat([b for p,b in pairs]))


class StreamingToy(ToySearch):
    def stream_opening(self,draws,updates,callback,**kw):
        root=self.d.new_full((1,len(self.d)),1/len(self.d));tree=self.tree(-1,0)
        for it in range(1,updates+1):
            ids=torch.where(draws==it)[0]
            if len(ids):callback(ids,*self.profiles(tree,root,root,it))


def fixture():
    torch.set_num_threads(1);d,t,c=game18();return d,t[:,:,:7]


@torch.no_grad()
def sequential_reference(searches,games,seed,updates):
    d,t=searches[0].d,searches[0].t;k=t.shape[-1];h=len(d);result=[]
    for seat in (0,1):
        us=torch.rand((games,k+1,3),dtype=torch.float64,generator=torch.Generator().manual_seed(seed+seat*1000003))
        scores=[]
        for i in range(games):
            W=(d.double()/d.double().sum())[None];ranges=[[d.new_full((1,h),1/h) for _ in (0,1)] for _ in (0,1)]
            blocks=[None,None];nodes=[0,0];base=[0,0];history=0
            for ply in range(k+1):
                actor=ply%2;last=history.bit_length()-1
                rows=[]
                for a,search in enumerate(searches):
                    if blocks[a] is None or int(blocks[a][0].degrees[nodes[a]])==0:
                        weights=torch.arange(1,updates+1,dtype=torch.float64);cdf=weights.cumsum(0)/weights.sum()
                        draw=int(torch.searchsorted(cdf,us[i,ply,a+1]))+1
                        tree=search.tree(last,actor);p,b=search.profiles(tree,*ranges[a],draw)
                        blocks[a]=(tree,p,b);nodes[a]=0;base[a]=history
                    tree,p,b=blocks[a];start=int(tree.offsets[nodes[a]]);end=start+int(tree.degrees[nodes[a]])
                    rows.append((tree.column[start:end],p[:,start:end],b[:,start:end],start))
                a=0 if actor==seat else 1;cols,p,_,_=rows[a];marginal=action_marginal(W,p,actor)
                chosen=int(torch.searchsorted(marginal[0].cumsum(0),us[i,ply,0]).clamp_max(len(cols)-1));column=int(cols[chosen])
                W=condition_action(W,p[:,chosen].double(),actor)
                if column==0:
                    win=t[:,:,last] if actor!=seat else 1-t[:,:,last];scores.append(float((W*win).sum()));break
                for a in (0,1):
                    cols,p,b,start=rows[a];j=int(torch.where(cols==column)[0][0]);ranges[a][actor]=valid_range(ranges[a][actor]*b[:,j])
                    nodes[a]=int(blocks[a][0].child[start+j])
                history|=1<<(column-1)
        result.append(scores)
    return result


def test_pair_matches_independent_sequential_reference():
    d,t=fixture();agents=[StreamingToy(d,t,4,1),ToySearch(d,t,2,7)]
    got=evaluate_search_pair(agents,24,lambda **kw:None,seed=731,updates=7,controls=False)
    expected=sequential_reference(agents,24,731,7)
    np.testing.assert_allclose(got['scores'],expected,atol=2e-7,rtol=2e-6)


def test_pair_two_four_ply_streams_and_independent_draws():
    d,t=fixture();agents=[StreamingToy(d,t,4,2),StreamingToy(d,t,4,9)]
    got=evaluate_search_pair(agents,24,lambda **kw:None,seed=137,updates=9,controls=False)
    expected=sequential_reference(agents,24,137,9)
    np.testing.assert_allclose(got['scores'],expected,atol=2e-7,rtol=2e-6)


def test_opening_two_pass_rows_match_full_profile():
    d,t=fixture();s=StreamingToy(d,t,4,3);draws=torch.tensor([2,5,5]);hist=[3,5,9]
    blocks=opening_blocks(s,draws,hist,7,lambda **kw:None);tree=s.tree(-1,0);root=d.new_full((1,len(d)),1/len(d))
    for i,b in enumerate(blocks):
        p,avg=s.profiles(tree,root,root,int(draws[i]))
        for history,(cols,pp,bb) in b.records.items():
            node=tree.masks.index(history);off=int(tree.offsets[node]);n=len(cols)
            torch.testing.assert_close(pp,p[0,off:off+n]);torch.testing.assert_close(bb,avg[0,off:off+n])


def test_unequal_fixed_pools_keep_single_pool_streams():
    d,t=fixture()
    class Opp:
        tag='fixed'
        def tensor_probabilities(self,histories,actor):
            p=d.new_zeros((len(histories),len(d),8))
            for i,hist in enumerate(histories):
                last=int(hist).bit_length()-1;p[i,:,last+2:]=1
                if last>=0:p[i,:,0]=.2
            return p/p.sum(2,keepdim=True)
    op=Opp();search=StreamingToy(d,t,4,4)
    both=evaluate_broad(search,[op,op],[12,8],lambda **kw:None,updates=7,seed=171,controls=False,cohort_size=4)
    for j,g in enumerate((12,8)):
        single=evaluate_broad(search,op,g,lambda **kw:None,updates=7,seed=171+j*1000000007,controls=False,cohort_size=4)
        np.testing.assert_allclose(both['comparisons'][j]['scores'],single['scores'],atol=1e-7)
