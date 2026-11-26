"""Cold final tree versus a persistent solve with two reporting averages.

The fresh average observes the SAME pre-update strategies as the historical
average. It never changes regrets, action policies, or the training counter.
"""
import argparse
import json
from pathlib import Path
import time
import traceback
import torch
from scripts.pbs18_persistent import PersistentEngine, ExactCompletion, engine, load_checkpoint, save_checkpoint
from scripts.run_pbs18_persistent import atomic, sync, utc


class WindowEngine(PersistentEngine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.window_start=self.counter.clone()
        self.window_sums=[torch.zeros_like(z) for z in self.sums]
        self.window_choice=torch.zeros_like(self.choice_sum)

    def start_window(self):
        self.window_start.copy_(self.counter)
        for z in self.window_sums:z.zero_()
        self.window_choice.zero_()

    def reset(self,*args):
        super().reset(*args)
        if hasattr(self,'window_start'):self.start_window()

    def step(self,observer=None):
        # Includes every update in the new window. These are extra statistics;
        # the production update that follows remains unchanged.
        weight=self.counter-self.window_start+1
        r=self.reaches(self.p,*self.ones)
        for s in (0,1):
            self.window_sums[s].add_(weight*r[s][:,self.tree.parents[s]]*self.p[s])
        own=(r[0][:,self.tree.boundary]*self.base[0][:,None]).reshape(-1,len(self.d))
        self.window_choice.add_(weight*own[:,None]*self.choice_p)
        del r,own
        return super().step(observer)


class WindowView:
    def __init__(self,e):self.e=e
    def __getattr__(self,name):return getattr(self.e,name)
    def average(self):return tuple(self.e.normalize(z,s) for s,z in enumerate(self.e.window_sums))
    def choice_average(self):
        z=self.e.window_choice;mass=z.sum(1,keepdim=True)
        return torch.where(mass>0,z/mass.clamp_min(1e-30),.5)


@torch.no_grad()
def main(a):
    torch.set_num_threads(4);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Use a new output directory; retain previous results')
    rows=[];start=time.perf_counter()
    def event(stage,**kw):
        row=dict(stage=stage,utc=utc(),elapsed_seconds=time.perf_counter()-start,**kw)
        atomic(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    event('setup')
    e,ext=load_checkpoint(a.checkpoint,'cuda',graph=True,engine_type=WindowEngine)
    e.start_window();d,t,net=e.d,e.truth,e.choice_leaf_net
    exact=ExactCompletion(d,t);initial=int(e.counter)
    manifest=dict(checkpoint=a.checkpoint,edges=e.tree.e,initial_updates=initial,
                  checkpoints=a.checkpoints,cold_updates=512,fresh_average='local linear 1..new_updates',
                  historical_average='uninterrupted global linear weights',tree_growth=False,
                  same_underlying_iterates=True,utc=utc())
    atomic(out/'manifest.json',manifest)
    def score(arm,view,updates,seconds):
        sync(d);before=time.perf_counter();z=exact.score(view);sync(d)
        row=dict(arm=arm,new_updates=updates,edges=e.tree.e,train_seconds=seconds,
                 evaluation_seconds=time.perf_counter()-before,**z)
        rows.append(row);atomic(out/'results.json',dict(manifest=manifest,rows=rows))
        event('scored',**row)
    score('historical',e,0,0.)
    cold=engine(d,t,net,ext,graph=True);sync(d);before=time.perf_counter()
    event('cold_solving',updates=512);cold.advance(512);sync(d)
    score('cold512',cold,512,time.perf_counter()-before)
    save_checkpoint(out/'cold512.pt',cold,ext);cold.close();del cold
    done=0;seconds=0.
    for target in a.checkpoints:
        event('continuing',done=done,target=target)
        before=time.perf_counter();e.advance(target-done);sync(d)
        seconds+=time.perf_counter()-before;done=target
        score('historical',e,target,seconds);score('fresh_window',WindowView(e),target,seconds)
        save_checkpoint(out/'continued.pt',e,ext)
    torch.save(dict(start=e.window_start.cpu(),sums=[z.cpu() for z in e.window_sums],
                    choice=e.window_choice.cpu()),out/'fresh_average.pt')
    # Check the smallest reported gap with float64 evaluation of the same policy.
    from scripts.pbs18_core import Tree
    full64=Tree(d.double(),t.double(),-1,0,shared_calls=True)
    checks={}
    for arm,view in [('historical',e),('fresh_window',WindowView(e))]:
        result=full64.evaluate(exact.policy(view).double(),*(x.double() for x in e.base))
        value=float(result['gap_percent'][0]);ref=[r for r in rows if r['arm']==arm][-1]['gap_percent']
        assert abs(value-ref)<1e-4,(arm,value,ref)
        checks[arm]=dict(gap_float64_percent=value,difference_pp=value-ref)
    atomic(out/'precision_check.json',checks);e.close()
    event('complete',precision_check=checks,rows=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--checkpoints',type=int,nargs='+',default=[128,512,1024,4096,16384])
    a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
        atomic(out/'status.json',dict(stage='failed',error=traceback.format_exc(),utc=utc()));raise
