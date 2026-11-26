"""Finite cheap-teacher comparison on ordinary saved PBSs, then batch tuning."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_dense_collection import DenseDataSearch
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    torch.set_num_threads(1); torch.manual_seed(161677)
    torch.set_float32_matmul_precision('highest'); torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(), 'No CPU fallback'
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    checkpoint=torch.load(a.source,map_location='cpu',weights_only=False)
    d,t,c=game55('cuda'); net=HalfCallValue(d,t,c).eval()
    net.load_state_dict(checkpoint['model'],strict=False)
    net.zero_residual=not bool(torch.count_nonzero(net.trunk[-1].weight) or torch.count_nonzero(net.trunk[-1].bias))
    data=checkpoint['replay']['data']; mask=data['source']==0
    rows=[]; batches=[]; chosen={}
    search=DenseDataSearch(d,t,net,refresh=4,batch_tuning={},terminal_updates=128)
    available=data['last'][mask].unique().tolist()
    for target in (20,36,49,60):
        last=min(available,key=lambda x:abs(x-target)); actor=0
        ids=(mask&(data['last']==last)&(data['actor']==actor)).nonzero().flatten()[:4]
        if not len(ids):continue
        x,y=(data[k][ids].cuda() for k in ('x','y')); w=hand_weights(d,x,y)
        reference=None; results={}
        for count in (512,64,32,16):
            search.clear(); torch.cuda.empty_cache(); start=time.perf_counter()
            result=search.solve(last,actor,x,y,count,values=True)
            torch.cuda.synchronize(); seconds=time.perf_counter()-start
            v=tuple(z.clone() for z in result['values']); del result
            assert all(bool(torch.isfinite(z).all()) and float(z.abs().max())<1.002 for z in v)
            if count==512:reference=v
            error=float(sum(((v[s]-reference[s]).square()*w[s]).sum(1).mean() for s in (0,1)).div(2).sqrt())
            record=dict(last=last,depth=search.depth(last),terminal=search.terminal(last),rows=len(ids),updates=count,
                        weighted_rmse_to512=error,seconds=seconds)
            rows.append(record);results[count]=record
            atomic_json(out/'probe_progress.json',record); print(json.dumps(record),flush=True)
        if search.terminal(last):continue
        search.clear();gc.collect();torch.cuda.empty_cache()
        trials=[]; peak=0.;declines=0
        # Measure the complete solve, including graph setup, as collection changes
        # public keys frequently. Also record amortized reuse at the same key.
        for batch in (1,4,16,32,64,128):
            xx=x[:1].expand(batch,-1).contiguous();yy=y[:1].expand(batch,-1).contiguous()
            search.batch_tuning={f'{search.depth(last)}:{last}':batch}
            search.clear();gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
            try:
                start=time.perf_counter();r=search.solve(last,actor,xx,yy,16,values=True)
                torch.cuda.synchronize();setup=time.perf_counter()-start;del r
                start=time.perf_counter();r=search.solve(last,actor,xx,yy,16,values=True)
                torch.cuda.synchronize();seconds=time.perf_counter()-start;del r
                record=dict(last=last,depth=search.depth(last),batch=batch,seconds=seconds,first_seconds=setup,
                            pbs_per_second=batch/seconds,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                trials.append(record);batches.append(record);print(json.dumps(record),flush=True)
                atomic_json(out/'probe_progress.json',record)
                rate=record['pbs_per_second'];declines=declines+1 if rate<.8*peak else 0;peak=max(peak,rate)
                if record['peak_gib']>24 or declines>=2:break
            except torch.cuda.OutOfMemoryError:
                search.clear();gc.collect();torch.cuda.empty_cache();break
        safe=[r for r in trials if r['peak_gib']<24]
        peak=max(r['pbs_per_second'] for r in safe)
        chosen[f'{search.depth(last)}:{last}']=min(r['batch'] for r in safe if r['pbs_per_second']>=.95*peak)
        search.batch_tuning={}
        atomic_json(out/'batch_tuning.json',dict(chosen=chosen,results=batches))
    search.clear()
    # A short teacher is an approximate target, not an equivalent solver.
    # Use 16 unless its error materially exceeds 32 on ordinary nonterminal PBSs.
    def mean_error(n):
        z=[r for r in rows if r['updates']==n and not r['terminal']]
        return sum(r['weighted_rmse_to512']**2 for r in z)/max(1,len(z))
    selected=16 if mean_error(16)<=1.6*mean_error(32)+.0001 else 32
    result=dict(source=a.source,source_round=checkpoint['active']['round'],quality=rows,
                batches=batches,chosen=chosen,selected_updates=selected,
                caveat='Small ordinary-PBS diagnostic against 512 updates, not equilibrium or playing strength.')
    atomic_json(out/'probe.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    main(p.parse_args())
