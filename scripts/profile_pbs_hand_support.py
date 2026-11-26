"""Read-only cost/accuracy envelope for restricting rare PRIVATE hands.

No actions are removed. Measure the discarded compatible-deal mass exactly;
this can bound a conditional-game BR gap without claiming whole-game safety.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.run_pbs30 import atomic_json


def retained(marginal,budget):
    order=marginal.argsort(stable=True);cumulative=marginal[order].cumsum(0)
    removed=order[cumulative<=budget]
    mask=torch.ones(len(marginal),dtype=torch.bool);mask[removed]=False
    return mask.nonzero().flatten()


def run():
    torch.set_num_threads(1);d,t,c=game55('cpu');d=d.double()
    rows=[]
    for path in sorted(Path('artifacts/pbs_handoff_20261118/positions').glob('N006_*.pt')):
        for p in torch.load(path,map_location='cpu',weights_only=False):
            x,y=p['x'][0].double(),p['y'][0].double();joint=x[:,None]*d*y[None];joint/=joint.sum()
            for budget in (0.,1e-8,1e-6,1e-4,1e-3,.01):
                a,b=(retained(joint.sum(axis),budget/2) for axis in (1,0))
                dropped=1-float(joint[a][:,b].sum());h=max(len(a),len(b))
                rows.append(dict(history=p['history'],last=p['last'],game=p['game'],seat=p['seat'],
                    public_ply=int(p['history']).bit_count(),budget=budget,retained=[len(a),len(b)],
                    padded_hands=h,dropped_mass=max(0.,dropped),
                    policy_memory_ratio=h/len(d),payoff_work_ratio=h*h/len(d)**2))
    out=Path('artifacts/pbs_hand_support_20261118');out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'results.json',rows)
    print(json.dumps([r for r in rows if r['budget']==1e-4],indent=2))


if __name__=='__main__':run()
