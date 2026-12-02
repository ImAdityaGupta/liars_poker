"""Borrowed reach buffers and value-only BR preserve exact read-only results."""
import torch
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_stream_selection import response
from scripts.pbs_current_selection import current_leaf
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(20261129)
    d,t,c,net,_=load('game',512);n,l,edges=uniform_counts(12)
    plan=dict(second=56,batch=3,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],len(d));e=StreamEngine(arena,d,t,net,56,3);e.compile_halves()
    x=torch.rand(3,len(d),device='cuda');y=torch.rand_like(x);x[:,::5]=0;y[:,::7]=0
    x/=x.sum(-1,keepdim=True);y/=y.sum(-1,keepdim=True)
    for i in range(32):
        for seat in (0,1):e.run_half(seat,[x,y],[torch.ones_like(x),torch.ones_like(y)],i)
    e.updating=False
    ordinary=[z.clone() for z in e.reaches(e.p,x,y)]
    scratch=e.scratch_reaches(e.p,x,y)
    for a,b in zip(ordinary,scratch):torch.testing.assert_close(a,b,atol=0,rtol=0)
    saved=[z.clone() for z in [*e.reg,e.choice_reg,e.response_reg]]
    rows=[]
    with current_leaf(e):
        for seat in (0,1):
            p,v=response(e,e.p,[x,y],seat)
            none,only=response(e,e.p,[x,y],seat,return_policy=False)
            assert none is None
            torch.testing.assert_close(v,only,atol=0,rtol=0)
            rows.append(dict(seat=seat,max_value_error=float((v-only).abs().max())))
    for a,b in zip(saved,[*e.reg,e.choice_reg,e.response_reg]):torch.testing.assert_close(a,b,atol=0,rtol=0)
    atomic(OUT/'readonly_scratch.json',dict(passed=True,rows=rows));event(stage='readonly_scratch_passed',rows=rows)


if __name__=='__main__':main()
