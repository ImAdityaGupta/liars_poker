"""Opening iteration curve from already saved reach-weighted average snapshots."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack,behavioral_realization_mean

def run():
    torch.set_num_threads(2)
    folder=Path('artifacts/pbs_n006_precision_20261117/opening')
    draws=np.load(folder/'draws.npy');belief=np.load(folder/'belief.npy',mmap_mode='r')
    d,t,c=game55('cpu');tr=Tree(d,t,-1,0,depth=4,shared_calls=True)
    out=Path('artifacts/pbs_opening_audit_20261117/opening_budget.json')
    rows=[];started=time.perf_counter()
    for i in np.argsort(draws):
        mean=behavioral_realization_mean(tr,belief[i])
        row=dict(updates=int(draws[i]),scores=[])
        for seat in (0,1):
            engine=OpeningCallAttack(tr,mean,seat);r=engine.solve()
            row['scores'].append({k:v for k,v in r.items() if k!='root_attacker_mass_values'})
            del engine;gc.collect()
        rows.append(row)
        temp=out.with_suffix('.tmp');temp.write_text(json.dumps(dict(rows=rows,seconds=time.perf_counter()-started),indent=2));temp.replace(out)
        print(json.dumps(row),flush=True);del mean;gc.collect()
    print(json.dumps(dict(complete=True,seconds=time.perf_counter()-started)),flush=True)

if __name__=='__main__':run()
