"""Reconstruct one suffix's full averaged policy from the recorded trunk."""
import torch
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_regret_codec import make_codec
from scripts.pbs_combinatorial_tree import CombinatorialTree


class SuffixReplay(HalfPassEngine):
    def __init__(self,d,truth,net,last,old_p1,new_p1,p2,priors,*,precision='f32',
                 averages=True,game_matmul_config=None,step_counters=None,average_start=0):
        # Inputs: [updates, batch, private hand]. Opponent's top policy is
        # unchanged between the two alternating half-passes.
        self.traces=[z.to(d.device) for z in (old_p1,new_p1,p2)]
        self.total_updates=len(old_p1)
        batch=old_p1.shape[1]
        tree=CombinatorialTree(truth.shape[-1],last,0,d.device,4)
        super().__init__(tree,d,truth,batch,net=net,graph=True)
        self.priors=[z.expand(batch,-1).clone() for z in priors]
        self.game_matmul_config=game_matmul_config
        self.trace_index=torch.zeros((),device=d.device,dtype=torch.int64)
        self.average_counter=torch.zeros((),device=d.device)
        self.average_start=average_start
        self.step_counters=(torch.arange(self.total_updates,device=d.device,dtype=torch.float32) if step_counters is None else
                            torch.as_tensor(step_counters,device=d.device,dtype=torch.float32))
        self.codecs={}
        if precision!='f32':
            for i,(name,z) in enumerate([('reg0',self.reg[0]),('reg1',self.reg[1]),
                                         ('choice',self.choice_reg),('response',self.response_reg)]):
                self.codecs[name]=make_codec(z,precision,291129+i*131)
        if not averages:self.discard_average_storage()

    def step(self,observer=None):
        # Clamping permits graph warmup when a test trace has only one update.
        index=self.trace_index.clamp_max(self.total_updates-1).reshape(1)
        self.counter.copy_(torch.index_select(self.step_counters,0,index).squeeze(0))
        self.average_counter.copy_(torch.where(self.trace_index>=self.average_start,self.counter,-1.))
        old,new,other=[torch.index_select(t,0,index).squeeze(0) for t in self.traces]
        for seat,first in ((0,old),(1,new)):
            prefix=[first,other];roots=[r*p for r,p in zip(self.priors,prefix)]
            self.half_pass(seat,roots,prefix)
            if self.codecs:
                self.codecs[f'reg{seat}'].roundtrip(self.reg[seat],self.counter)
                name='choice' if seat==0 else 'response'
                self.codecs[name].roundtrip(self.choice_reg if seat==0 else self.response_reg,self.counter)
                self.normalize(self.reg[seat],seat,out=self.p[seat])
        self.counter.add_(1);self.trace_index.add_(1)

    def reset(self,x,y):
        super().reset(x,y)
        if hasattr(self,'trace_index'):self.trace_index.zero_();self.average_counter.zero_()

    def replay(self):
        self.compile(*self.priors)
        self.advance(self.total_updates)
        return self
