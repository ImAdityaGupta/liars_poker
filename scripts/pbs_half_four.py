"""Four-ply exact half-mixture blocks; no neural calls or intermediate resolve."""
import gc
import torch
from scripts.pbs_half_exact_search import ExactHalfSearch,ExactHalfBroadEngine


class SingleGraphHalfEngine(ExactHalfBroadEngine):
    """Exact leaves have no refresh flag: one graph serves both inherited slots."""
    def prepare_graphs(self,x,y):
        if not self.graph_requested or self.graphs or x.device.type!='cuda':return
        self.reset(x,y)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(4):self.step()
        torch.cuda.current_stream().wait_stream(stream)
        self.reset(x,y);graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):self.step()
        self.graphs={True:graph,False:graph};self.reset(x,y)

    def run(self,*args,**kw):
        kw.setdefault('log',getattr(self,'progress_log',None))
        return super().run(*args,**kw)


class FourPlyHalfSearch(ExactHalfSearch):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw);self.saved_pbs=[];self.histories=[]

    def depth(self,last):
        if self.terminal(last):return super().depth(last)
        return 4

    def set_histories(self,histories):self.histories=list(map(int,histories))

    def _engine(self,last,actor,n):
        if self.terminal(last):return super()._engine(last,actor,n)
        key=last,actor,n
        if key!=self.deep_key:
            self.clear()
            self.deep_engine=SingleGraphHalfEngine(self.tree(last,actor),self.net,n,
                refresh=1,graph=last>=0,chunk=2048,stable_numerics=True)
            self.deep_engine.log_every=64;self.deep_key=key
            self.deep_engine.progress_log=getattr(self,'progress_log',None)
        return self.deep_engine

    def stream_blocks(self,last,actor,x,y,updates,draws,callback):
        # Save only compact roots and draws. Full policies/iterates are neither
        # retained nor mistaken for supervised value labels.
        self.saved_pbs.append(dict(last=last,actor=actor,x=x.cpu(),y=y.cpu(),
            draws=draws.cpu(),updates=updates,depth=self.depth(last),histories=self.histories.copy()))
        return super().stream_blocks(last,actor,x,y,updates,draws,callback)
