"""Reload the saved study and repeat grow/solve cycles without losing history."""
import argparse
import gc
import json
from pathlib import Path
import time
import torch
from scripts.pbs18_persistent import ExactCompletion, grow, load_checkpoint, save_checkpoint
from scripts.pbs_gsg_search import GSGTree, select_growth
from scripts.run_pbs18_persistent import atomic, sync, utc


@torch.no_grad()
def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise RuntimeError('Choose fresh output path')
    torch.set_num_threads(4);rows=[];schedule=[];started=time.perf_counter()
    def event(**kw):
        row=dict(utc=utc(),seconds=time.perf_counter()-started,**kw)
        atomic(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    e,ext=load_checkpoint(a.checkpoint,'cuda',graph=True)
    exact=ExactCompletion(e.d,e.truth);d=e.d
    event(stage='loaded',edges=e.tree.e,retained_updates=int(e.counter))
    e.close();del e;gc.collect()
    for arm in ('persistent','reset_average'):
        e,ext=load_checkpoint(a.checkpoint,'cuda',graph=True)
        work=0;seconds=0.;setup=0.;iterations=0;idx=0
        def score(phase):
            before=time.perf_counter();z=exact.score(e);sync(d);eval_time=time.perf_counter()-before
            row=dict(arm=arm,phase=phase,edges=e.tree.e,added_updates=iterations,edge_updates=work,
                train_seconds=seconds,setup_seconds=setup,evaluation_seconds=eval_time,average_iterations=int(e.counter),**z)
            rows.append(row);atomic(out/'results.json',dict(checkpoint=a.checkpoint,rows=rows,schedule=schedule))
            event(stage='scored',**row)
            save_checkpoint(out/f'{arm}.pt',e,ext)
        score('loaded')
        for target in a.edges:
            initial=e.tree.e
            for stage in range(a.stages):
                before=time.perf_counter();e.advance(a.updates);sync(d)
                seconds+=time.perf_counter()-before;work+=e.tree.e*a.updates;iterations+=a.updates
                before=time.perf_counter()
                if arm=='persistent':
                    p=e.average();r=e.reaches(p,*e.base)
                    mass=((r[0][:,e.tree.boundary]@d)*r[1][:,e.tree.boundary]).sum(-1)
                    allowance=initial+(target-initial)*(stage+1)//a.stages-e.tree.e
                    chosen,cost,detail=select_growth(e.tree,mass,torch.zeros_like(mass),allowance,18,share=0.)
                    schedule.append(dict(target=target,stage=stage,chosen=chosen,edges_added=cost))
                ext+=schedule[idx]['chosen'];idx+=1
                e=grow(e,GSGTree(18,-1,0,d.device,2,ext),mode=arm,graph=True)
                sync(d);setup+=time.perf_counter()-before
                event(stage='grown',arm=arm,target=target,growth_stage=stage+1,edges=e.tree.e)
            before=time.perf_counter();e.advance(a.settle);sync(d)
            seconds+=time.perf_counter()-before;work+=e.tree.e*a.settle;iterations+=a.settle
            score(f'edges{target}')
        e.close();del e;gc.collect()
    event(stage='complete',rows=len(rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--output',required=True)
    p.add_argument('--edges',type=int,nargs='+',default=[11428,22856,45712]);p.add_argument('--stages',type=int,default=4)
    p.add_argument('--updates',type=int,default=32);p.add_argument('--settle',type=int,default=512)
    a=p.parse_args()
    try:main(a)
    except Exception:
        import traceback
        atomic(Path(a.output)/'status.json',dict(stage='failed',error=traceback.format_exc(),utc=utc()))
        raise
