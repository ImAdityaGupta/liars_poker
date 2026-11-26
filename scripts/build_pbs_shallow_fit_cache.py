"""Finite, resumable offline restricted-game baseline cache and matched fit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs_half_baseline_fit import load_data
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,restricted_gap
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');log(kind='waiting_for_gpu_lock');fcntl.flock(lock,fcntl.LOCK_EX)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    state,data,*_=load_data();del state;gc.collect()
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval();n=len(data['last'])
    x,y=data['x'].cuda(),data['y'].cuda();keys=2*data['last']+data['actor']
    results=dict(rows=n,updates=a.updates,sweep=[],groups=[])
    values=[torch.empty_like(x),torch.empty_like(y)];done=torch.zeros(n,dtype=torch.bool)
    path=out/'cache.pt'
    if path.exists():
        old=torch.load(path,map_location='cpu',weights_only=False)
        assert torch.equal(old['x'],data['x']) and torch.equal(old['y'],data['y'])
        assert old['updates']==a.updates
        values=[v.cuda() for v in old['values']];done=old['done'];del old
    def persist():
        save(path,dict(updates=a.updates,values=[v.cpu() for v in values],done=done,
            **{k:data[k] for k in ('last','actor','history_lo','history_hi','x','y')}))
    with torch.no_grad():
        # Sweep on the same 128 early/mid-game PBSs; larger caps are measured.
        available=torch.where((data['last']>=12)&(data['last']<=30))[0]
        root_last=int(data['last'][available[len(available)//2]])
        sample=torch.where(data['last']==root_last)[0][:128]
        if len(sample)<128:sample=sample.repeat((127//len(sample))+1)[:128]
        tr=SharedMassTree(d,t,root_last,0,depth=2)
        for batch in (8,16,32,64,128):
            e=SimpleLeafEngine(tr,net,batch,mode='call',graph=True)
            e.run(x[sample[:batch]],y[sample[:batch]],4)
            torch.cuda.synchronize();start=time.perf_counter()
            for ix in sample.split(batch):e.run(x[ix],y[ix],a.updates)
            torch.cuda.synchronize();elapsed=time.perf_counter()-start
            row=dict(batch=batch,rows=len(sample),last=root_last,seconds=elapsed,rows_per_second=len(sample)/elapsed)
            results['sweep'].append(row);log(kind='batch_sweep',**row)
            del e;gc.collect();torch.cuda.empty_cache()
        best=max(results['sweep'],key=lambda q:q['rows_per_second'])['batch']
        results['chosen_batch']=best;log(kind='cache_start',batch=best,total=n,completed=int(done.sum()))
        for key in keys.unique().tolist():
            ids=torch.where((keys==key)&~done)[0]
            if not len(ids):continue
            last,actor=key//2,key%2
            cap=min(best*(4 if last>=56 else 2 if last>=40 else 1),len(ids))
            tr=SharedMassTree(d,t,last,actor,depth=2)
            e=SimpleLeafEngine(tr,net,cap,mode='call',graph=True)
            start=time.perf_counter();gapmax=0.
            for ix in ids.split(cap):
                r=e.run(x[ix],y[ix],a.updates)
                for seat in (0,1):values[seat][ix]=r['values'][seat]
                gap=restricted_gap(e)[:len(ix)]
                assert bool(torch.isfinite(gap).all()) and float(gap.min())>-2e-5
                gapmax=max(gapmax,50*float(gap.max()));done[ix]=True
            torch.cuda.synchronize()
            row=dict(last=last,actor=actor,rows=len(ids),batch=cap,seconds=time.perf_counter()-start,max_restricted_gap_percent=gapmax)
            results['groups'].append(row);atomic_json(out/'results.json',results)
            log(kind='cache_group',completed=int(done.sum()),total=n,**row)
            del e,tr,r;gc.collect();torch.cuda.empty_cache()
            if len(results['groups'])%8==0:persist()
        assert bool(done.all()) and all(bool(torch.isfinite(v).all()) for v in values)
        persist();results['seconds']=time.perf_counter()-began;results['complete']=True;atomic_json(out/'results.json',results)
    log(kind='cache_complete',rows=n,seconds=results['seconds'])
    del net,values,x,y;gc.collect();torch.cuda.empty_cache();fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    if a.fit:
        command=[sys.executable,'-u','scripts/run_pbs_half_baseline_fit.py','--out',str(out/'fit'),'--shallow-screen',str(path)]
        log(kind='matched_fit_start',command=command)
        subprocess.run(command,check=True)
    log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--updates',type=int,default=128);p.add_argument('--fit',action='store_true');p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--updates',str(a.updates)]+(['--fit'] if a.fit else []),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
