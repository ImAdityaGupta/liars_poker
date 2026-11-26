"""Reusable single-policy solver workspaces with independent CUDA streams.

No changes to regrets, leaf arithmetic, iteration counts or policy sampling.
Concurrency preserves each original batch shape, including A011's batch one.
"""
import time
import contextlib
from unittest.mock import patch
import torch
from scripts.pbs_general_block_response import Packet,Topology,budget,mode,gsg_mean_rows
from scripts.pbs_recursive_growth import FullHandRows


@contextlib.contextmanager
def private_capture(stream):
    # torch.cuda.graph otherwise uses a shared default capture stream, even
    # inside a different current-stream context. Separate captures must retain
    # distinct cuBLAS workspaces when their graphs execute concurrently.
    original=torch.cuda.graph
    def graph(*args,**kwargs):
        kwargs.setdefault('stream',stream)
        return original(*args,**kwargs)
    with patch.object(torch.cuda,'graph',graph):yield


class UniformWorkspace:
    def __init__(self,agent,last,actor,x,y):
        self.agent=agent;self.s=getattr(agent,'search',agent);self.last=last;self.actor=actor
        self.tree=self.s.tree(last,actor);self.topology=Topology(self.tree)
        self.T=budget(agent,last);self.device=self.s.d.device
        self.deep=self.s.depth(last)>2
        if hasattr(self.s,'terminal') and self.s.terminal(last):
            raise ValueError('Terminal queries retain their existing observer')
        self.stream=torch.cuda.Stream() if x.is_cuda else None
        if self.stream:self.stream.wait_stream(torch.cuda.current_stream())
        import contextlib
        with mode(agent), (torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext()), (private_capture(self.stream) if self.stream else contextlib.nullcontext()):
            if self.deep:
                # Detach the engine from the search's one-entry cache. This
                # workspace owns it even when another workspace is prepared.
                self.s.clear();self.engine=self.s._engine(last,actor,len(x))
                self.engine.prepare_graphs(x,y)
            else:
                self.engine=self.s.engine_type(self.tree,self.s.net,len(x),False,graph=x.is_cuda)
        if self.stream:self.stream.synchronize()

    def begin(self,x,y,draws,edges):
        e=self.engine;self.x=x;self.y=y;self.draws=torch.as_tensor(draws).cpu()
        self.edges=tuple(map(int,edges));self.ee=torch.tensor(self.edges,device=self.device)
        self.wanted=set(self.draws.tolist());self.captures=[]
        self.capture_indices={}
        for it in self.wanted:
            ids=torch.where(self.draws==it)[0]
            src=torch.zeros_like(ids) if len(x)==1 else ids
            self.capture_indices[it]=(ids,src.to(self.device))
        if self.deep:e.reset(x,y)
        else:
            e.x.copy_(x);e.y.copy_(y);e.draws.fill_(self.T);e.reset();e.real_rows=len(x)

    def capture(self,it,p,b):
        ids,src=self.capture_indices[it]
        self.captures.append((ids,p[src[:,None],self.ee[None]].clone(),
                              b[src[:,None],self.ee[None]].clone()))

    def submit(self):
        e=self.engine
        for it in range(1,self.T+1):
            if self.deep:
                e.fresh=(it-1)%e.refresh==0
                if e.graphs and it not in self.wanted:e.graphs[e.fresh].replay()
                else:e.step((lambda p,b,it=it:self.capture(it,p,b)) if it in self.wanted else None)
            else:
                e.advance(it)
                if it in self.wanted:self.capture(it,e.pack(*e.iterate),e.pack(*e.averages[0]))

    def finish(self):
        e=self.engine;tr=self.tree
        if self.deep:mean=e.sums[0][:,self.ee]/(self.T*(self.T+1)/2)
        else:
            average=e.pack(*e.averages[0]);ones=torch.ones_like(self.x);reach=tr.reaches(average,ones,ones)
            own=torch.where((tr.actors[tr.parent[self.ee]]==0)[None,:,None],reach[0][:,tr.parent[self.ee]],reach[1][:,tr.parent[self.ee]])
            mean=average[:,self.ee]*own
        pp=torch.empty(len(self.draws),len(self.edges),len(self.s.d));bb=torch.empty_like(pp)
        for ids,p,b in self.captures:pp[ids]=p.cpu();bb[ids]=b.cpu()
        self.captures=[]
        return Packet(self.topology,mean.cpu(),pp,bb,self.edges,0.)


class GSGWorkspace:
    def __init__(self,agent,root,x,y,extensions=None,reuse_leaf=False):
        self.agent=agent;self.root=root;self.x=x;self.y=y;self.device=agent.d.device;self.T=budget(agent,root.bit_length()-1)
        self.stream=torch.cuda.Stream() if x.is_cuda else None
        if self.stream:self.stream.wait_stream(torch.cuda.current_stream())
        import contextlib
        with (torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext()), (private_capture(self.stream) if self.stream else contextlib.nullcontext()):
            self.engine,self.cx,self.cy,self.mapping,self.metrics=agent.prepare(root.bit_length()-1,root.bit_count()%2,x,y,extensions=extensions)
            self.tree=self.engine.tree;self.topology=Topology(self.tree)
            if reuse_leaf and len(self.tree.boundary):
                from scripts.pbs_gsg_fast_leaf import FastRectHalfLeaf
                e=self.engine
                e.leaf=FastRectHalfLeaf(e.d,e.truth,self.tree.lasts[self.tree.boundary],self.tree.actor,
                                       agent.leaf_chunk,1,reuse_choice=True)
            self.engine.prepare_graph(self.cx,self.cy)
            self.fallback=FullHandRows(self.tree,self.engine.p,self.mapping,agent.d,agent.t,x,y)
        if self.stream:self.stream.synchronize()

    def begin(self,x,y,draws,edges):
        self.draws=torch.as_tensor(draws).cpu();self.edges=tuple(map(int,edges));self.wanted=set(self.draws.tolist());self.captures=[]
        self.engine.reset(self.cx,self.cy);self.engine.raw_beliefs=self.root==0
        self.capture_indices={it:torch.where(self.draws==it)[0] for it in self.wanted}
        ee=torch.tensor(self.edges,device=self.device);tr=self.tree
        self.lift_base=x.new_empty(len(x),len(ee),len(self.agent.d));self.lift_groups=[]
        for seat,key in ((0,'p1'),(1,'p2')):
            ids=torch.where(tr.actors[tr.parent[ee]]==seat)[0];es=ee[ids]
            self.lift_base[:,ids]=self.fallback.fallback[seat][:,tr.lasts[tr.parent[es]]+1,tr.column[es]]
            self.lift_groups.append((ids,self.mapping[key],tr.local[es]))

    def lift(self,p):
        out=self.lift_base.clone()
        for seat,(ids,hands,local) in enumerate(self.lift_groups):
            out[:,ids[:,None],hands[None]]=p[seat][:,local]
        return out

    def capture(self,it,p,b):
        ids=self.capture_indices[it]
        self.captures.append((ids,self.lift(p),self.lift(b)))

    def submit(self):
        e=self.engine
        for it in range(1,self.T+1):
            if it in self.wanted:e.step(lambda p,b,it=it:self.capture(it,p,b))
            elif e.graph is not None:e.graph.replay()
            else:e.step()

    def finish(self):
        mean=gsg_mean_rows(self.engine,self.mapping,self.agent.d,self.agent.t,self.x,self.y,self.edges,self.T,
                           topology=self.topology,fallback=self.fallback).cpu()
        pp=torch.empty(len(self.draws),len(self.edges),len(self.agent.d));bb=torch.empty_like(pp)
        for ids,p,b in self.captures:
            for idx in ids.tolist():pp[idx]=p[0].cpu();bb[idx]=b[0].cpu()
        self.captures=[]
        return Packet(self.topology,mean,pp,bb,self.edges,0.,raw_beliefs=self.root==0)


@torch.no_grad()
def execute(work, concurrent=True):
    """Entries are (workspace,x,y,draws,edges); prepare graphs before this call."""
    start=time.perf_counter()
    with mode(work[0][0].agent):
        for w,x,y,draws,edges in work:
            w.begin(x,y,draws,edges)
        if concurrent and work[0][0].device.type=='cuda':
            current=torch.cuda.current_stream()
            for w,*_ in work:w.stream.wait_stream(current)
            for w,*_ in work:
                with torch.cuda.stream(w.stream):w.submit()
            for w,*_ in work:w.stream.synchronize()
        else:
            for w,*_ in work:w.submit()
        result=[w.finish() for w,*_ in work]
    elapsed=time.perf_counter()-start
    for packet in result:packet.seconds=elapsed/len(result)
    return result,elapsed
