"""Short half-mixture reply models batched across different latest claims.

This is an attacker-model accelerator, not a replacement of the frozen target.
Rows share a padded two-action layout. Each row has its own legal root raises
and exact root-CALL matrix. Reply legality and later terminal payoffs are shared.
"""
import torch
from scripts.pbs_current_half_learning import CurrentHalfEngine
from scripts.pbs_compact_runtime import SharedMassTree


class RaggedReplyEngine(CurrentHalfEngine):
    def __init__(self,d,t,net,lasts,*,graph=True,min_last=None):
        self.row_call=None
        lasts=torch.as_tensor(lasts,device=d.device,dtype=torch.long)
        assert bool((lasts>=0).all()) and bool((lasts<t.shape[-1]-1).all())
        tree=SharedMassTree(d,t,int(lasts.min()) if min_last is None else min_last,0,depth=2,shared_calls=True)
        super().__init__(tree,net,len(lasts),False,graph=False,refresh=4,share_graph_pool=True)
        claims=torch.arange(tree.last+1,tree.k,device=d.device)
        self.legal0=torch.cat((torch.ones(len(lasts),1,device=d.device,dtype=torch.bool),claims[None]>lasts[:,None]),1)[:,:,None].to(d.dtype)
        self.uniform0=(self.legal0/self.legal0.sum(1,keepdim=True)).expand(-1,-1,len(d)).clone()
        self.row_call=(-(2*t[:,:,lasts]-1)*d[:,:,None]).permute(2,0,1).contiguous()
        self.reset()
        if graph and d.is_cuda:
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self.step()
            torch.cuda.current_stream().wait_stream(stream);self.reset()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):self.step()
            self.refresh_graphs={True:g,False:g};self.reset()

    def configure(self,lasts):
        lasts=torch.as_tensor(lasts,device=self.x.device,dtype=torch.long)
        assert len(lasts)==len(self.x) and bool((lasts>=self.tree.last).all())
        claims=torch.arange(self.tree.last+1,self.tree.k,device=self.x.device)
        self.legal0[:,1:,0].copy_(claims[None]>lasts[:,None])
        self.uniform0.copy_(self.legal0/self.legal0.sum(1,keepdim=True))
        self.row_call.copy_((-(2*self.tree.t[:,:,lasts]-1)*self.tree.d[:,:,None]).permute(2,0,1))

    def backup(self,need=None):
        q0,q1,values=super().backup(need)
        if self.row_call is not None and q0 is not None:
            q0[:,0]=torch.einsum('bij,bj->bi',self.row_call,self.y)
        # CurrentHalfEngine uses centered q values and does not use values.
        return q0,q1,values

    @torch.no_grad()
    def root_means(self,x,y,updates):
        self.x.copy_(x);self.y.copy_(y);self.draws.fill_(max(updates));self.reset();self.real_rows=len(x)
        result={}
        for it in range(1,max(updates)+1):
            self.advance(it)
            if it in updates:
                p=self.averages[0][0]
                full=p.new_zeros(len(x),self.tree.k+1,len(self.tree.d));full[:,0]=p[:,0];full[:,self.tree.last+2:]=p[:,1:]
                result[it]=full.permute(0,2,1).clone()
        return result


class ShortReplySuffix:
    """Cheap first post-opening defender reply; hybrid fallback afterwards.

    Uses the final opening's own-realization marginals as approximate internal
    beliefs. This is explicitly a surrogate for the mixture of carried private
    belief states, not an exact replacement. A public-history-only model.
    """
    def __init__(self,d,t,net,hybrid,topology,mean,updates=16,batch=8,band=8):
        from collections import OrderedDict
        self.d,self.t,self.net,self.hybrid=d,t,net,hybrid
        self.topology,self.mean=topology,mean
        self.updates,self.batch,self.band=updates,batch,band
        self.engines=OrderedDict();self.rows=0;self.fallback_rows=0
        self.setup_seconds=0.;self.solve_seconds=0.

    def ranges(self,h):
        from scripts.pbs18_value_v2 import valid_range
        _,path,boundary=self.topology.route(0,h)
        assert boundary==h
        values=[]
        for seat in (0,1):
            own=[e for s,e in path if s==seat]
            raw=self.mean[own[-1]][None] if own else self.mean.new_ones(1,len(self.d))
            values.append(valid_range(raw))
        return values

    @torch.no_grad()
    def tensor_probabilities(self,histories,actor):
        import time,gc
        result=self.d.new_zeros(len(histories),len(self.d),self.t.shape[-1]+1)
        groups={};fallback=[]
        for i,h in enumerate(histories):
            last=h.bit_length()-1
            if last==self.t.shape[-1]-1:result[i,:,0]=1;continue
            boundary=self.topology.route(0,h)[2]
            if actor!=0 or boundary!=h:fallback.append(i);continue
            groups.setdefault(last//self.band,[]).append(i)
        if fallback:
            result[fallback]=self.hybrid.tensor_probabilities([histories[i] for i in fallback],actor)
            self.fallback_rows+=len(fallback)
        for group,ids in sorted(groups.items()):
            low=group*self.band
            for start in range(0,len(ids),self.batch):
                part=ids[start:start+self.batch];padded=part+[part[-1]]*(self.batch-len(part))
                lasts=[histories[i].bit_length()-1 for i in padded]
                xy=[self.ranges(histories[i]) for i in padded]
                x=torch.cat([r[0] for r in xy]).to(self.d.device);y=torch.cat([r[1] for r in xy]).to(self.d.device)
                if group not in self.engines:
                    if len(self.engines)>=2:self.engines.popitem(last=False);gc.collect();torch.cuda.empty_cache()
                    tick=time.perf_counter();self.engines[group]=RaggedReplyEngine(self.d,self.t,self.net,lasts,min_last=low)
                    torch.cuda.synchronize();self.setup_seconds+=time.perf_counter()-tick
                engine=self.engines[group];self.engines.move_to_end(group);engine.configure(lasts)
                tick=time.perf_counter();p=engine.root_means(x,y,[self.updates])[self.updates]
                result[part]=p[:len(part)];torch.cuda.synchronize();self.solve_seconds+=time.perf_counter()-tick
                self.rows+=len(part)
        return result
