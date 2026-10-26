"""Isolate precomputed-choice and cached-inference parity on a failing smoke root."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_cfr69_p2_four_claim import setup,rollout
from types import SimpleNamespace

torch.set_num_threads(1)
folder=Path('artifacts/cfr69_r_checks_20261024/column_smoke')
args=SimpleNamespace(**json.loads((folder/'config.json').read_text()))
engine,br=setup(args)
pairs=np.load(Path(args.base_table)/'hand_pairs.npy')
panel=np.load(folder/'panel.npy');indices=np.load(folder/'indices.npy')
at=next(i for i,r in enumerate(panel) if tuple(r)==(2,17,60,61))
roots=panel[:16];hids=[sum(1<<int(c) for c in r) for r in roots]
allfirst=br.depth_one_choices_many(np.repeat(np.asarray(hids,dtype=object),126),np.tile(np.arange(126),16),0,history_batch_size=16).reshape(16,126)
first=allfirst[at];root=tuple(map(int,panel[at]));hid=sum(1<<c for c in root)
initial_reach=br._reach(hid,0).copy()
initial_actions,initial_values=br._native_values(hid,np.array([91]),0)
initial_rows={hid|(1<<c):br._probs(hid|(1<<c)).copy() for c in range(root[-1]+1,69)}
# Reproduce preceding roots in the same worker task, including reference checks.
for previous in range(at):
    rr=tuple(map(int,panel[previous]));ff=allfirst[previous]
    aa=ff[pairs[:,0]]!=-1
    rg=np.random.default_rng(np.random.SeedSequence([args.seed,int(indices[previous])]))
    dd=rg.random((len(pairs)*args.reps,69),dtype=np.float32)
    xx=np.repeat(pairs[:,0],args.reps).astype(np.uint8);yy=np.repeat(pairs[:,1],args.reps).astype(np.uint8)
    kk=np.repeat(aa,args.reps)
    rollout(engine,rr,xx[kk],yy[kk],dd[kk],first_choices=ff,cached=True)
    rollout(engine,rr,xx,yy,dd,first_choices=None,cached=False)
single=br.depth_one_choices_many([hid]*126,np.arange(126),0,history_batch_size=32)
print('initial differences',np.flatnonzero(first!=single).tolist(),flush=True)
now_actions,now_values=br._native_values(hid,np.array([91]),0)
mass=float(br.blockers[91]@br._reach(hid,0))
print(dict(first=int(first[91]),now=int(single[91]),mass=mass,actions=initial_actions,initial=(initial_values/mass).tolist(),now_values=(now_values/mass).tolist(),reach_error=float(abs(initial_reach-br._reach(hid,0)).max()),row_error=max(float(abs(v-br._probs(h)).max()) for h,v in initial_rows.items())),flush=True)
rng=np.random.default_rng(np.random.SeedSequence([args.seed,int(indices[at])]))
draw=rng.random((len(pairs)*args.reps,69),dtype=np.float32)
active=first[pairs[:,0]]!=-1
h0=np.repeat(pairs[:,0],args.reps).astype(np.uint8);h1=np.repeat(pairs[:,1],args.reps).astype(np.uint8)
results={}
for name,pre,cached,compact in [('compact',True,True,True),('full_pre',True,True,False),('full_auto',False,True,False),('full_direct',False,False,False)]:
    keep=np.repeat(active,args.reps) if compact else np.ones(len(h0),bool)
    before=time.time()
    v=rollout(engine,root,h0[keep],h1[keep],draw[keep],first_choices=first if pre else None,cached=cached)
    out=np.where(engine.truth[root[-1]].cpu().numpy()[pairs[:,0],pairs[:,1]],-1.,1.).astype(np.float32)
    out[active if compact else slice(None)]=v.reshape(-1,args.reps).mean(1)
    results[name]=out
    delta=out-results['compact']
    bad=np.flatnonzero(abs(delta)>2e-4)
    print(name,dict(seconds=time.time()-before,max=float(abs(delta).max()),bad=len(bad),pairs=pairs[bad[:10]].tolist()),flush=True)
    print('first choices now diff',np.flatnonzero(first!=br.depth_one_choices_many([hid]*126,np.arange(126),0)).tolist(),flush=True)
