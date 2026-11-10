"""Real-column profiling and exact +/-1 compression census; never saves policy."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,load,Columns,FourCFR,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);root=a.root;out=root/'cfr_profile_20261101.json'
    paths=[root/'columns'/n for n in ('selfplay','call_p1','d1_p1_00','d1_p1_01')]
    t=time.perf_counter();g=Game(load(root/'baseline'));store=Columns(g,paths)
    result=dict(load_seconds=time.perf_counter()-t,census=[])
    for path,v in zip(paths,store.arrays):
        count=0
        for lo in range(0,len(v),1024):count+=int(np.count_nonzero(np.abs(v[lo:lo+1024])!=1))
        size=v.size;packed=((size+31)//32)*12+count*2
        result['census'].append(dict(name=path.name,entries=size,exceptions=count,packed_gib=packed/2**30))
    s=FourCFR(g,store,0);s.restore(root/'solves/p1_02/checkpoint.pt')
    timing=[]
    def lookup(public,pair,last):
        t=time.perf_counter();p=public.cpu().numpy();q=g.pair_index[pair[:,0],pair[:,1]].cpu().numpy();t1=time.perf_counter()
        values=[v[p,q].astype(np.float32) for v in store.arrays];t2=time.perf_counter()
        v=torch.stack([torch.as_tensor(x,device=g.device) for x in values],1);t3=time.perf_counter()
        timing.append((len(p),t1-t,t2-t1,t3-t2));return v
    store.lookup=lookup
    result['updates']=[]
    for i in range(3):
        timing.clear();r=s.update(32768,32768,524288)
        r.update(lookup_calls=len(timing),leaf_rows=sum(x[0] for x in timing),
                 index_to_cpu_s=sum(x[1] for x in timing),gather_s=sum(x[2] for x in timing),
                 values_to_gpu_s=sum(x[3] for x in timing),peak_gib=torch.cuda.max_memory_allocated()/2**30)
        result['updates'].append(r);print(json.dumps(r),flush=True);write_json(out,result)
    try:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
            s.update(32768,32768,524288)
        result['profile']=prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=25)
    except Exception as e:result['profile_error']=str(e)
    write_json(out,result);print(json.dumps(result),flush=True)

if __name__=='__main__':main()
