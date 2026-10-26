"""Full-size CFR timing using REPLICATED PILOT VALUES, not training targets.

This touches all 45.6 GiB of baseline storage and allocates distinct compact
responder payloads. Repeated pilot rows are deliberately artificial; the
resulting policies are not candidates and no win-rate claim is meaningful.
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.cfr69_four_storage import FourValueStore
from scripts.cfr69_p2_four_solver import FourActionCFR
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from liars_poker.serialization import load_policy
from scripts.run_cfr69_nested_table_first import write_json


def full_size_store(engine,pairs,args):
    public=np.asarray(list(combinations(range(69),4)),np.uint8)
    store=FourValueStore(69,126,pairs,engine.truth.cpu().numpy(),public[:,-1],args.library,args.threads)
    source=Path(args.pilot)
    b=np.load(source/'b_gpu_2048/values.npy',mmap_mode='r')
    j=np.load(source/'j_gpu_2048/values.npy',mmap_mode='r')
    pattern=torch.from_numpy(np.stack((b,j),axis=-1))
    torch.set_num_threads(8)
    for lo in range(0,len(public),len(pattern)):
        hi=min(lo+len(pattern),len(public))
        store.dense[lo:hi].copy_(pattern[:hi-lo])
    store.present[:]=3
    if args.extra:
        actions=np.load(source/'long_8_128/first_actions.npy')
        values=np.load(source/'long_8_128/values.npy',mmap_mode='r')
        raises=actions>=0
        masks=np.zeros((len(actions),2),np.uint64)
        for h in range(126): masks[:,h//64] |= raises[:,h].astype(np.uint64)<<np.uint64(h%64)
        counts=raises.sum(1)
        prefix=np.r_[0,np.cumsum(counts)]
        packed=np.zeros((prefix[-1],126),np.float16)
        rank=np.cumsum(raises,axis=1)-1
        r,p=np.nonzero(raises[:,pairs[:,0]])
        packed[prefix[r]+rank[r,pairs[p,0]],pairs[p,1]]=values[r,p]
        repeated=np.arange(len(public))%len(actions)
        full_masks=np.ascontiguousarray(masks[repeated])
        full_prefix=np.r_[0,np.cumsum(counts[repeated])]
        payload=torch.empty((int(full_prefix[-1]),126),dtype=torch.float16)
        for lo in range(0,len(public),len(actions)):
            hi=min(lo+len(actions),len(public))
            begin,end=int(full_prefix[lo]),int(full_prefix[hi])
            payload[begin:end].copy_(torch.from_numpy(packed[:end-begin]))
        for extra in range(args.extra):
            # Distinct physical value arrays, so menu scaling does not cheat
            # through multiple pointers to the same cache-resident payload.
            data=payload if extra==0 else payload.clone()
            store.extra.append(dict(offsets=np.ascontiguousarray(full_prefix[:-1]),
                                    masks=full_masks,values=data))
        store._pointers()
    torch.set_num_threads(1)
    return store


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output',required=True)
    ap.add_argument('--blueprint',default='artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
    ap.add_argument('--pilot',default='artifacts/cfr69_q_four_claim_pilot_20261024')
    ap.add_argument('--library',default='artifacts/cfr69_four_store.so')
    ap.add_argument('--extra',type=int,default=1)
    ap.add_argument('--threads',type=int,default=20)
    ap.add_argument('--batch',type=int,default=8192)
    ap.add_argument('--microbatches',type=int,default=1)
    ap.add_argument('--parent-batch',type=int,default=32768)
    ap.add_argument('--value-batch',type=int,default=500000)
    ap.add_argument('--updates',type=int,default=4)
    ap.add_argument('--export',action='store_true')
    ap.add_argument('--cached-opponent',action='store_true')
    ap.add_argument('--uniform-second',action='store_true',help='Timing stress: uniform legal second-decision fallback')
    ap.add_argument('--reset-regrets',action='store_true',help='Timing stress: repeat the initial policy profile; not training')
    args=ap.parse_args()
    if args.uniform_second and not args.cached_opponent:
        ap.error('Uniform stress profile requires --cached-opponent')
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'config.json',vars(args))
    start=time.perf_counter()
    engine=BatchedOpeningRollout(args.blueprint,'cuda')
    _,spec=load_policy(args.blueprint)
    pairs,weights=deal_distribution(spec,engine.hands)
    print('Allocating and filling full-size host tables',flush=True)
    store=full_size_store(engine,pairs,args)
    load_seconds=time.perf_counter()-start
    print(json.dumps({'host_tables_ready_seconds':load_seconds}),flush=True)
    solver=FourActionCFR(engine,pairs,weights,store,cached_opponent=args.cached_opponent)
    if args.uniform_second:
        for width,row,row_start in solver.second_groups:
            idx=row_start[:,None]+torch.arange(width,device='cuda')[None]
            solver.second_fallback[idx]=1./width
    torch.cuda.synchronize()
    init_seconds=time.perf_counter()-start
    print(json.dumps({'solver_ready_seconds':init_seconds}),flush=True)
    reports=[]
    for iteration in range(args.updates):
        if args.reset_regrets:
            for name in ('open','response','first','second','menu'):
                getattr(solver,name+'_regret').zero_()
        before=store.lookup_seconds
        record=solver.update(args.batch,args.microbatches,args.value_batch,args.parent_batch)
        record['lookup_host_seconds']=store.lookup_seconds-before
        reports.append(record)
        print(json.dumps(record),flush=True)
        write_json(out/'progress.json',dict(status='running',completed=iteration+1,total=args.updates,last=record))
    export_seconds=None
    if args.export:
        start=time.perf_counter();solver.export_p2(out/'benchmark_only_policy')
        export_seconds=time.perf_counter()-start
        marker=out/'benchmark_only_policy/complete.json'
        write_json(marker,json.loads(marker.read_text())|{'benchmark_only':True,'values':'replicated-pilot-rows'})
    summary=dict(config=vars(args),benchmark_only=True,load_seconds=load_seconds,
                 initialization_seconds=init_seconds,updates=reports,export_seconds=export_seconds,
                 host_baseline_gib=store.dense.nbytes/2**30,
                 host_responder_gib=sum(x['values'].nbytes for x in store.extra)/2**30,
                 gpu_peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    median=float(np.median([r['seconds'] for r in reports[1:]]))
    summary['median_update_seconds_excluding_first']=median
    summary['projected_2000_at_current_microbatches_minutes']=median*2000/60
    summary['projected_2000_2x_then_3x_minutes']=median/args.microbatches*5000/60
    write_json(out/'metrics.json',summary)
    write_json(out/'progress.json',dict(status='complete',completed=len(reports),total=args.updates))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('updates','config')}),flush=True)


if __name__=='__main__': main()
