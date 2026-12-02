"""Compare long solves with storage-rounding after EACH player's update."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import gc
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_regret_codec import make_codec
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.run_pbs_continuation_policy import load


class PrecisionEngine(HalfPassEngine):
    def __init__(self,*args,precision='f32',**kwargs):
        super().__init__(*args,**kwargs);self.precision=precision
        self.codecs={}
        if precision!='f32':
            for i,(name,z) in enumerate([('reg0',self.reg[0]),('reg1',self.reg[1]),
                                        ('choice',self.choice_reg),('response',self.response_reg)]):
                self.codecs[name]=make_codec(z,precision,291129+i*131)

    def half_pass(self,seat,roots,prefix,**kwargs):
        value=super().half_pass(seat,roots,prefix,**kwargs)
        if self.codecs:
            self.codecs[f'reg{seat}'].roundtrip(self.reg[seat],self.counter)
            name='choice' if seat==self.tree.actor else 'response'
            z=self.choice_reg if name=='choice' else self.response_reg
            self.codecs[name].roundtrip(z,self.counter)
            self.normalize(self.reg[seat],seat,out=self.p[seat])
        return value

    def step(self,observer=None):
        for seat in (0,1):self.half_pass(seat,self.base,self.ones)
        self.counter.add_(1)


@torch.no_grad()
def main(a):
    d,t,c,net,path=load('game',512)
    tree=CombinatorialTree(t.shape[-1],a.last,0,d.device,a.depth)
    torch.manual_seed(291129)
    x=torch.rand(1,len(d),device=d.device).square();x/=x.sum(-1,keepdim=True)
    y=torch.rand_like(x).square();y/=y.sum(-1,keepdim=True)
    rows=[];reference={}
    for precision in a.precisions:
        e=PrecisionEngine(tree,d,t,net=net,graph=True,precision=precision);e.compile(x,y)
        for stop in a.updates:
            start=time.perf_counter();count=stop-int(e.counter);e.advance(count);torch.cuda.synchronize()
            duration=time.perf_counter()-start
            p,r,v,br=e.inspect();mass=((x@d)*y).sum()
            values=[float((v[s][:,0]*e.base[s]).sum()/mass) for s in (0,1)]
            gap=float(sum((br[s][:,0]*e.base[s]).sum() for s in (0,1))/mass)
            root=e.tree.local[:int(e.tree.degrees[0])]
            opening=p[0][:,root].cpu()
            if precision=='f32':reference[stop]=(opening,values,gap)
            ref=reference[stop]
            row=dict(precision=precision,update=stop,seconds_per_update=duration/count,gap=gap,values=values,
                     max_root_policy_error=float((opening-ref[0]).abs().max()),
                     mean_root_tv=float((opening-ref[0]).abs().sum(1).mean()/2),
                     value_error=max(abs(u-v) for u,v in zip(values,ref[1])),gap_error=gap-ref[2])
            rows.append(row);atomic(OUT/f'precision_l{a.last}_d{a.depth}{a.tag}.json',dict(rows=rows))
            event(stage='precision_probe',**row)
        e.close();del e,p,r,v,br;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--last',type=int,default=45);p.add_argument('--depth',type=int,default=4)
    p.add_argument('--updates',type=int,nargs='+',default=[128,512,2048,8192])
    p.add_argument('--precisions',nargs='+',default=['f32','nearest','stochastic']);p.add_argument('--tag',default='')
    main(p.parse_args())
