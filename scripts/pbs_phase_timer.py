"""Optional CUDA/CPU phase timing, leaving numerical operations unchanged."""
import time
from collections import defaultdict
import torch


class PhaseTimer:
    def __init__(self):self.enabled=False;self.rows=[]

    def wrap(self,obj,name,label):
        original=getattr(obj,name)
        def wrapped(*a,**kw):
            if not self.enabled:return original(*a,**kw)
            start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
            start.record();tick=time.perf_counter()
            result=original(*a,**kw)
            cpu=time.perf_counter()-tick;end.record();self.rows.append((label,start,end,cpu))
            return result
        setattr(obj,name,wrapped)

    def attach(self,stream):
        self.wrap(stream.store,'load','parent_load_normalize')
        self.wrap(stream.store,'save_half','parent_save')
        self.wrap(stream.store,'prefetch','parent_prefetch')
        if stream.early:self.wrap(stream.early,'record','early_average')
        if stream.overlay:self.wrap(stream.overlay,'prepare','children_all')
        original=stream.engine
        def engine(plan):
            e=original(plan)
            manager=stream.global_manager
            if manager is not None and not getattr(manager,'phase_wrapped',False):
                self.wrap(manager,'prepare','global_children');manager.phase_wrapped=True
            if not getattr(e,'phase_wrapped',False):
                self.wrap(e,'run_half','parent_solve');e.phase_wrapped=True
            return e
        stream.engine=engine

    def finish(self):
        torch.cuda.synchronize();out=defaultdict(lambda:dict(cuda_seconds=0.,cpu_seconds=0.,calls=0))
        for label,start,end,cpu in self.rows:
            row=out[label];row['cuda_seconds']+=start.elapsed_time(end)/1000;row['cpu_seconds']+=cpu;row['calls']+=1
        self.rows=[];return dict(out)
