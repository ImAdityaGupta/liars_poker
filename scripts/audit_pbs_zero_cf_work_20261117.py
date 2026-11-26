"""Read-only estimate of exactly zero counterfactual frontier work.

Only an ALL-ZERO opponent likelihood vector makes a whole value row irrelevant
to that player's regret update. Joint reach zero, or own reach zero, is not
sufficient. Saved profiles are pre-update; phase1 subsequently changes P1.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_core import Tree
from scripts.pbs_opening_call_attack import behavioral_realization_mean

torch.set_num_threads(2);began=time.perf_counter()
ROOT=Path('artifacts/pbs_n006_precision_20261117/opening');OUT=Path('artifacts/pbs_opening_audit_20261117')
draws=np.load(ROOT/'draws.npy');policies=np.load(ROOT/'sampled.npy',mmap_mode='r')
d,t,_=game55('cpu');tree=Tree(d,t,-1,0,4,shared_calls=True)
incoming=torch.full((tree.n,),-1,dtype=torch.long);raises=(tree.child>=0).nonzero().flatten();incoming[tree.child[raises]]=raises
nodes=tree.boundary;e2=incoming[nodes];e1=incoming[tree.parent[e2]]
results=[]
for i in np.argsort(draws)[[0,-1]]:
    own=behavioral_realization_mean(tree,policies[i]);totals=torch.zeros(5,dtype=torch.float64);by_claim={}
    for ids in torch.arange(len(nodes)).split(4096):
        r0=own[e1[ids]];r1=own[e2[ids]]
        a0=r0.ne(0).any(1);a1=r1.ne(0).any(1)
        totals+=torch.tensor([len(ids),int(a0.sum()),int(a1.sum()),int((a0&a1).sum()),int((a0|a1).sum())])
        for last in tree.lasts[nodes[ids]].unique().tolist():
            take=tree.lasts[nodes[ids]]==last
            prev=by_claim.setdefault(last,[0,0,0]);prev[0]+=int(take.sum());prev[1]+=int(a0[take].sum());prev[2]+=int(a1[take].sum())
    row=dict(updates=int(draws[i]),frontiers=int(totals[0]),p1_phase_relevant_fraction=float(totals[2]/totals[0]),
        p2_phase_preupdate_relevant_fraction=float(totals[1]/totals[0]),both_zero_fraction=float(1-totals[4]/totals[0]),
        both_nonzero_fraction=float(totals[3]/totals[0]),by_last_claim=by_claim)
    results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='by_last_claim'}),flush=True)
    (OUT/'zero_cf_work.json').write_text(json.dumps(dict(rows=results,seconds=time.perf_counter()-began,
        caveat='Counts only; does not establish a measured speedup. Phase1 support is a pre-update proxy. Neural refresh caches need separate treatment before pruning can preserve behavior.'),indent=2))
    del own;gc.collect()
