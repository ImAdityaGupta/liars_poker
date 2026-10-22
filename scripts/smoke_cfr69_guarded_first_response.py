"""Small real-root smoke test for the guarded response run."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.run_cfr69_guarded_first_response import (
    B_PATH,J_PATH,P22_PATH,action_list,action_columns,collect_root,menu_engine,
    root_outside,solve_guarded,make_response_rows,apply_guard_fallback,
    fresh_responder_score)

torch.set_num_threads(1)
root=(11,12); out=Path('artifacts/cfr69_guarded_first_response_smoke')
opening=np.load(P22_PATH).astype(np.float32)
policy,spec=load_policy(str(B_PATH)); br=BatchedLimitedBestResponse(policy,depth=1)
actions=action_list(root[1],br.k)
engines={'B':menu_engine('B',B_PATH,opening),'J':menu_engine('J',B_PATH,opening),
         'R0':menu_engine('R0',B_PATH,opening)}
from scripts import run_cfr69_guarded_first_response as runner
runner.REPS=1; runner.RUN=out
cols=[]
for name,engine in engines.items():
    cols.append(collect_root(*root,name,engine,br,opening,out,source_hash='smoke'))
truth=np.stack(br.truth); call=np.empty((len(actions),br.n,br.n),np.float32)
call[0]=np.where(truth[root[1]],-1,1)
for i,a in enumerate(actions[1:],1):call[i]=np.where(truth[a],-1,1)
v=np.stack([*cols,call],axis=-1)
chance=np.asarray([[adjustment_factor(spec,(),h0)*adjustment_factor(spec,h0,h1)
                    for h1 in br.hands] for h0 in br.hands],dtype=np.float64)
chance*=opening[:,root[0],None]
bp=br._probs((1<<root[0])|(1<<root[1]))[:,action_columns(actions)]
bp=np.asarray(bp,dtype=np.float32);bp/=np.maximum(bp.sum(1,keepdims=True),1e-30)
outside=root_outside(v,chance,bp)
p,g,q=solve_guarded(v,chance,bp,outside,iterations=25,device='cuda')
p,support=apply_guard_fallback(p,g[:,0],chance,bp)
hid,full=make_response_rows(root,actions,p)
assert np.isfinite(p).all() and np.isfinite(g).all() and np.isfinite(q).all()
assert np.allclose(p.sum(1),1,atol=1e-5) and np.allclose(g.sum(1),1,atol=1e-5)
assert np.allclose(q.sum(2),1,atol=1e-5) and full.shape==(br.n,br.k+1)
score,_=fresh_responder_score(None,spec,opening,{hid:full},policy)
report={'status':'passed','root':root,'rows':sum(x.shape[0]*x.shape[1]*x.shape[2] for x in cols),
        'cfr_iterations':25,'outside_min':float(outside.min()),'outside_max':float(outside.max()),
        'mean_guard_entry':float(g[:,0].mean()),'fallback_hands':int(np.count_nonzero(support<.05)),
        'p1_tv_from_B':float(.5*np.mean(np.abs(p-bp).sum(1))),
        'overlay_responder_score':score}
out.mkdir(parents=True,exist_ok=True);(out/'smoke.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report),flush=True)
