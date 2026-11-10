"""Read-only consistency check of the original supervised PBS dataset."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18

torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
d,t,c=game18('cuda')
data=torch.load('artifacts/pbs18_20261103/main/dataset.pt',map_location='cuda',weights_only=True)
for name,rows in data.items():
    if not isinstance(rows,dict):continue
    x,y=rows['x'],rows['y'];m0=x*(y@d.T);m1=y*(x@d);z=m0.sum(1)
    error=((m0*rows['v0']).sum(1)+(m1*rows['v1']).sum(1)).abs()/z
    print(name,'zero_sum_max',float(error.max()),'bad',int((error>1e-4).sum()),flush=True)
    j=int(error.argmax());last=int(rows['last'][j]);actor=int(rows['actor'][j])
    print('worst',j,last,actor,'gap',float(rows['gap'][j]),flush=True)
    out=Tree(d,t,last,actor).solve(x[j:j+1],y[j:j+1],updates=256,max_updates=2048,tolerance=.02)
    for s in (0,1):print(s,'old',rows['v'+str(s)][j].tolist(),'new',out['values'][s][0].tolist(),flush=True)
    print('new_gap',float(out['gap_percent'][0]),flush=True)
