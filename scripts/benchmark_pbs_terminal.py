"""Bounded 5v5 terminal solver sweep on CUDA. Never resumes a learner."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_terminal_solver import TerminalEngine
from scripts.pbs_plateau_diagnostics import write_json


@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path(a.source,'PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    torch.manual_seed(8111421);d,t,c=game55('cuda')
    panel=torch.load(a.panel,map_location='cpu',weights_only=False);data=panel['data']
    records=[];quality=[];start=time.perf_counter()
    def emit(**r):
        r['elapsed']=time.perf_counter()-start
        print(json.dumps(r),flush=True)
        with (out/'terminal_events.jsonl').open('a') as f:f.write(json.dumps(r)+'\n')
        write_json(out/'terminal_results.json',dict(records=records,quality=quality,elapsed=r['elapsed'],status=r['kind']))
    def beliefs(last,batch):
        ids=torch.argsort((data['last']-last).abs(),stable=True)[:min(16,len(data['last']))]
        ids=ids[torch.arange(batch)%len(ids)]
        return data['x'][ids].cuda(),data['y'][ids].cuda(),bool((data['last'][ids]==last).all())
    for remaining in a.remaining:
        if time.perf_counter()-start>a.seconds:break
        last=t.shape[-1]-remaining-1;tree=SharedMassTree(d,t,last,0,depth=None,shared_calls=True)
        best=None
        for batch in a.batches:
            if time.perf_counter()-start>a.seconds:break
            # Conservative cap before constructing graph scratch allocations.
            estimate=40*batch*tree.n*len(d)*d.element_size()
            if estimate>12*2**30:
                emit(kind='memory_skip',remaining=remaining,batch=batch,estimated_gib=estimate/2**30);continue
            x,y,matched=beliefs(last,batch);engine=None
            try:
                torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                engine=TerminalEngine(tree,batch,graph=True)
                warm=engine.run(x,y,8,evaluate=False)
                result=engine.run(x,y,a.timing_updates,evaluate=False)
                seconds=result['seconds'];rate=batch*a.timing_updates/seconds
                r=dict(remaining=remaining,last=last,nodes=tree.n,edges=tree.e,batch=batch,updates=a.timing_updates,
                    setup_seconds=warm['setup_seconds'],seconds=seconds,root_updates_per_second=rate,
                    projected_512_seconds=seconds*512/a.timing_updates,
                    projected_512_seconds_per_root=seconds*512/a.timing_updates/batch,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,matched_last=matched)
                records.append(r);emit(kind='timing',**r)
                if best is None or rate>best['root_updates_per_second']:best=r
                del result,warm
            except torch.cuda.OutOfMemoryError:
                emit(kind='oom',remaining=remaining,batch=batch)
                break
            finally:
                del engine;gc.collect();torch.cuda.empty_cache()
        if best and time.perf_counter()-start<a.seconds:
            batch=min(best['batch'],8);x,y,matched=beliefs(last,batch)
            engine=TerminalEngine(tree,batch,graph=True)
            for updates in a.quality_updates:
                if time.perf_counter()-start>a.seconds:break
                result=engine.run(x,y,updates,evaluate=True)
                r=dict(remaining=remaining,last=last,batch=batch,updates=updates,seconds=result['seconds'],
                    setup_seconds=result['setup_seconds'],gap_percent=result['gap_percent'].cpu().tolist(),
                    ev=result['ev'].cpu().tolist(),matched_last=matched)
                quality.append(r);emit(kind='quality',**r)
            del engine,result;gc.collect();torch.cuda.empty_cache()
        del tree;gc.collect();torch.cuda.empty_cache()
    emit(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--panel',default='artifacts/pbs_plateau_20261114/B/panel.pt')
    p.add_argument('--seconds',type=float,default=900);p.add_argument('--timing-updates',type=int,default=64)
    p.add_argument('--remaining',type=int,nargs='+',default=[4,6,8,10,12,14,16])
    p.add_argument('--batches',type=int,nargs='+',default=[1,8,32,128,512])
    p.add_argument('--quality-updates',type=int,nargs='+',default=[128,512,2048])
    main(p.parse_args())
