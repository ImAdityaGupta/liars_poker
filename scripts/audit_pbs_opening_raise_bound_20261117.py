"""Finite CPU certificate using the game's highest-true-claim structure."""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import OpeningCallAttack

torch.set_num_threads(2)
d,t,_=game55('cpu');tree=Tree(d,t,-1,0,depth=4,shared_calls=True)
mean=np.load('artifacts/pbs_n006_precision_20261117/opening/mean.npy',mmap_mode='r')
engine=OpeningCallAttack(tree,mean,0);result=engine.safe_last_raise_bound()
Path('artifacts/pbs_opening_audit_20261117/highest_true_bound.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
stronger=engine.optimistic_defender_tail_bound()
assert stronger['defender_win_upper_bound_percent'] <= result['defender_win_upper_bound_percent']+1e-6
Path('artifacts/pbs_opening_audit_20261117/optimistic_tail_bound.json').write_text(json.dumps(stronger,indent=2))
print(json.dumps(stronger),flush=True)
