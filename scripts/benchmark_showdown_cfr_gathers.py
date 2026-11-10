"""Sweep real CFR gathers at a retained checkpoint, including high thread counts."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
import sys,time,json,gc
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import Game,load,Columns,FourCFR,write_json

root=ROOT/'artifacts/showdown_2v5_meta_20261031'
sys.stdout=(root/'cfr_gather_sweep_20261101.log').open('a',buffering=1);sys.stderr=sys.stdout
torch.set_num_threads(1)
g=Game(load(root/'baseline'))
store=Columns(g,[root/'columns'/n for n in ('selfplay','call_p1','d1_p1_00','d1_p1_01')])
s=FourCFR(g,store,0);s.restore(root/'solves/p1_02/checkpoint.pt')
results=[]
reference=None
# Real checkpoint/identical RNG restored for every setting. Compare all regret,
# average and menu tensors after one update, not just scalar leaf values.
for layout in ('columns','interleaved'):
    if layout=='interleaved':
        store.close();s.store=None;del store;gc.collect()
        store=Columns(g,[root/'columns'/n for n in ('selfplay','call_p1','d1_p1_00','d1_p1_01')],layout=layout)
        s.store=store
    for workers in (0,2,4,8,16,32):
        store.configure_gather(workers);s.restore(root/'solves/p1_02/checkpoint.pt')
        times=[]
        for j in range(3):
            row=s.update(32768,32768,524288);times.append(row['seconds'])
            if j==0:
                tensors=[*s.regret,*s.average,s.menu]
                if reference is None:reference=[x.cpu() for x in tensors];errors=[]
                else:
                    errors=[]
                    for x,r in zip(tensors,reference):
                        xf,rf=x.flatten(),r.flatten();error=0.
                        for lo in range(0,len(xf),8*1024**2):
                            xx=xf[lo:lo+8*1024**2].cpu();rr=rf[lo:lo+len(xx)]
                            error=max(error,float((xx-rr).abs().max()))
                            torch.testing.assert_close(xx,rr,rtol=2e-5,atol=2e-5)
                        errors.append(error)
        result=dict(layout=layout,workers=workers,seconds=times,median=float(np.median(times)),
                    max_update_error=max(errors,default=0),peak_gib=torch.cuda.max_memory_allocated()/2**30)
        results.append(result);print(json.dumps(result),flush=True)
        write_json(root/'cfr_gather_sweep_20261101.json',results)
store.close()
