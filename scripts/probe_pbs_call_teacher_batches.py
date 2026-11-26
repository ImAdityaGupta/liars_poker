"""Bounded high-side batch sweep on the new fitted CALL-residual model."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json


def worker(a):
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs_representation import make_model
    from scripts.pbs_call_teacher_research import CallResidualSearch
    torch.set_grad_enabled(False);torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');saved=torch.load(Path(a.preparation)/'call_compact.pt',map_location='cpu',weights_only=False)
    net=make_model(d,t,c,saved['model_config'],saved['model']).eval();last,batch=a.case
    capture=torch.load('artifacts/pbs_half_followup_20261115/frozen_capture.pt',map_location='cpu',weights_only=False)['queries']
    ids=torch.where(capture['last']==last)[0];assert len(ids)
    ids=ids.repeat((batch+len(ids)-1)//len(ids))[:batch]
    x,y=capture['x'][ids].cuda(),capture['y'][ids].cuda()
    search=CallResidualSearch(d,t,net,opening_updates=512,refresh=4);search.batch=lambda last,actor:batch
    torch.cuda.reset_peak_memory_stats();tick=time.perf_counter();search.solve(last,0,x,y,8,values=False);torch.cuda.synchronize();setup=time.perf_counter()-tick
    times=[]
    for _ in range(2):
        tick=time.perf_counter();r=search.solve(last,0,x,y,64,values=True);torch.cuda.synchronize();times.append(time.perf_counter()-tick)
        assert all(bool(torch.isfinite(z).all()) for z in r['values'])
    result=dict(last=last,depth=search.depth(last),batch=batch,seconds64=min(times),pbs_per_second=batch/min(times),
                setup_seconds=setup,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic_json(Path(a.out)/f'case_{last}_{batch}.json',result);print(json.dumps(result),flush=True)


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rows=[];chosen={}
    for last,batches in [(20,(8,16,32,64)),(48,(2,4,8,16,32))]:
        successful=[]
        for batch in batches:
            path=out/f'case_{last}_{batch}.json'
            if not path.exists():
                with (out/f'case_{last}_{batch}.log').open('w') as f:
                    p=subprocess.run([sys.executable,'-u',__file__,'--out',a.out,'--preparation',a.preparation,
                                      '--case',str(last),str(batch)],stdout=f,stderr=subprocess.STDOUT,timeout=180)
                if p.returncode:
                    error=(out/f'case_{last}_{batch}.log').read_text()
                    if 'out of memory' in error.lower():break
                    raise RuntimeError(error[-4000:])
            z=json.loads(path.read_text());successful.append(z);rows.append(z);print(json.dumps(z),flush=True)
        assert successful
        peak=max(z['pbs_per_second'] for z in successful)
        chosen[f'{successful[0]["depth"]}:{last}']=min(z['batch'] for z in successful if z['pbs_per_second']>=.95*peak)
        atomic_json(out/'batch_tuning.json',dict(chosen=chosen,rows=rows))
    from scripts.pbs_call_teacher_research import append_report
    append_report('New CALL-residual batch sweep completed. Larger batches were tested explicitly; choose the smallest batch within5% of peak measured throughput.\n\n```json\n'+json.dumps(dict(chosen=chosen,rows=rows),indent=2)+'\n```')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115/tuning')
    p.add_argument('--preparation',default='artifacts/pbs_call_teacher_20261115/preparation');p.add_argument('--case',type=int,nargs=2);a=p.parse_args()
    worker(a) if a.case else main(a)
