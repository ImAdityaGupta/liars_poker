"""Read-only actual-vs-internal beliefs at the first handoff.

Reconstruct the fourth public action from saved prefixes and cached attacker
decisions. Never send the scoring joint distribution into a search or attacker.
This is an offline diagnostic of unsafe model-based belief updates, not a new
deployable policy input.
"""
import io
import json
from pathlib import Path
import sqlite3
import sys
import zlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_d1_precision import save_state
from scripts.run_pbs30 import atomic_json

BASE=Path('artifacts/pbs_n006_precision_20261117')
STUDY=Path('artifacts/pbs_handoff_20261118')
OUT=Path('artifacts/pbs_handoff_beliefs_20261118')


def cached_decision(db,h):
    row=db.execute("SELECT data FROM block_arrays WHERE kind='decision' AND hid=?",(hex(h),)).fetchone()
    if row is None:raise KeyError('Missing saved attacker decision '+hex(h))
    with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as f:return torch.from_numpy(f['a000'].copy())


@torch.no_grad()
def run():
    torch.set_num_threads(1);d,t,c=game55('cpu');OUT.mkdir(parents=True,exist_ok=True)
    rows=[];private=[]
    for seat in (0,1):
        db=sqlite3.connect((STUDY/f'queries_p{seat+1}.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            for game in range(16):
                key=f'confirmation_p{seat+1}_{game:05d}'
                prefix=torch.load(BASE/'prefixes'/(key+'.pt'),map_location='cpu',weights_only=False)
                if prefix.get('done'):continue
                h=prefix['history'];last=h.bit_length()-1;assert h.bit_count()==3
                columns=torch.tensor([0]+list(range(last+2,t.shape[-1]+1)))
                actual=prefix['policy'][None] if seat==1 else (cached_decision(db,h)[None,None,:]==columns[None,:,None]).float()
                actual=actual/actual.sum(1,keepdim=True)
                prob=action_marginal(prefix['joint'],actual,1);prob/=prob.sum(1,keepdim=True)
                rng=np.random.default_rng();rng.bit_generator.state=prefix['rng']
                chosen=min(int(np.searchsorted(prob[0].numpy().cumsum(),rng.random())),len(columns)-1)
                action=int(columns[chosen])
                if action==0 or action==t.shape[-1]:continue
                x=prefix['x'];y=valid_range(prefix['y']*prefix['belief'][chosen][None])
                history=h|(1<<(action-1))
                saved=torch.load(STUDY/'positions'/f'N006_{key}.pt',map_location='cpu',weights_only=False)[0]
                assert history==int(saved['history'])
                torch.testing.assert_close(x,saved['x'],atol=0,rtol=0)
                # CPU reduction ordering differs slightly from the scored CUDA
                # path. Validate tightly, then use the actual saved beliefs.
                torch.testing.assert_close(y,saved['y'],atol=2e-8,rtol=2e-6)
                x,y=saved['x'],saved['y']
                joint=condition_action(prefix['joint'],actual[:,chosen].double(),1)[0]
                model=x[0,:,None].double()*d.double()*y[0,None,:].double();model/=model.sum()
                marginal_tv=[];conditional_tv=[];call_error=[]
                for own in (0,1):
                    real=joint if own==0 else joint.T;assumed=model if own==0 else model.T
                    rm=real.sum(1);mm=assumed.sum(1)
                    marginal_tv.append(float((rm-mm).abs().sum()/2))
                    rc=real/rm[:,None].clamp_min(1e-300);mc=assumed/mm[:,None].clamp_min(1e-300)
                    conditional_tv.append(float(((rc-mc).abs().sum(1)*rm).sum()/2))
                    # Fixed P1 payoff of CALL by P1 at this even-ply boundary.
                    payoff=(1-2*t[:,:,action-1].double())
                    if own==1:payoff=-payoff.T
                    call_error.append(float((((rc-mc)*payoff).sum(1).abs()*rm).sum()))
                row=dict(seat=seat,game=game,history=str(history),last=action-1,
                    joint_tv=float((joint-model).abs().sum()/2),marginal_tv=marginal_tv,
                    opponent_conditional_tv=conditional_tv,conditional_call_value_mae=call_error,
                    actual_vs_average='Includes fixed attacker actions and private sampled vs average-belief policies; not automatically an implementation error')
                rows.append(row);private.append(dict(**saved,scoring_joint=joint))
        finally:db.close()
    atomic_json(OUT/'results.json',rows);save_state(OUT/'offline_scoring_panel.pt',private)
    summary={f'p{s+1}':dict(n=sum(r['seat']==s for r in rows),
        mean_joint_tv=float(np.mean([r['joint_tv'] for r in rows if r['seat']==s])),
        mean_conditional_opponent_tv=float(np.mean([r['opponent_conditional_tv'][s] for r in rows if r['seat']==s])),
        mean_call_value_mae=float(np.mean([r['conditional_call_value_mae'][s] for r in rows if r['seat']==s]))) for s in (0,1)}
    atomic_json(OUT/'summary.json',summary);print(json.dumps(summary))


if __name__=='__main__':run()
