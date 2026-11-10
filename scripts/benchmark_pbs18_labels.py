"""Bounded full-terminal label batch sweep on the dedicated research GPU."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,time,json,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.run_pbs18 import random_ranges
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
d,t,c=game18('cuda');rows=[]
for last,batches in ((0,(128,)),(6,(2048,4096))):
    tree=Tree(d,t,last,1)
    for b in batches:
        x,y=random_ranges(b,10,'cuda',b+last)
        torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        try:
            out=tree.solve(x,y,updates=64);torch.cuda.synchronize()
            row=dict(last=last,batch=b,seconds=time.perf_counter()-start,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     gap_mean=float(out['gap_percent'].mean()),gap_max=float(out['gap_percent'].max()))
            row['roots_per_second']=b/row['seconds'];rows.append(row);print(json.dumps(row),flush=True)
            del out
        except torch.OutOfMemoryError:
            print(json.dumps(dict(last=last,batch=b,oom=True)),flush=True);break
        gc.collect();torch.cuda.empty_cache()
Path('artifacts/pbs18_20261103/label_batch_sweep_high.json').write_text(json.dumps(rows,indent=2))
