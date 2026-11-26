"""Explain which actual local decisions changed when adding search depth."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,SPEC
from liars_poker.env import rules_for_spec
from scripts.run_pbs30 import atomic_json

torch.set_num_threads(1)
d,t,counts=game55('cpu');rules=rules_for_spec(SPEC)
categories=['CALL']+[claim[0] for claim in rules.claims]
names=['CALL']+[claim[0]+' '+', '.join(f'{n} of rank {r}' for r,n in rules.claim_requirements(i))
    for i,claim in enumerate(rules.claims)]
records=[]
for path in sorted(Path('artifacts/pbs_frontier_cost_20261118').glob('root_*.pt')):
    saved=torch.load(path,map_location='cpu',weights_only=False);position=saved['position']
    shallow=saved['solved']['shallow'];deep=saved['solved']['full'];m=shallow['marginal'];claims=shallow['claims']
    p,q=shallow['root_policy'],deep['root_policy']
    changes=.5*(p-q).abs().sum(1)*m;hands=changes.topk(3).indices
    mass=[]
    for label,policy in [('half2',p),('half4',q)]:
        action=(policy*m[:,None]).sum(0);blocks={}
        for col,prob in zip(claims.tolist(),action.tolist()):blocks[categories[col]]=blocks.get(categories[col],0.)+prob
        top=action.topk(min(4,len(action))).indices.tolist()
        mass.append(dict(method=label,category_mass=blocks,top_actions=[dict(action=names[int(claims[j])],probability=float(action[j])) for j in top]))
    examples=[]
    for hand in hands.tolist():
        delta=q[hand]-p[hand];actions=delta.abs().topk(min(4,len(delta))).indices.tolist()
        examples.append(dict(hand_counts=counts[hand].int().tolist(),model_probability=float(m[hand]),
            weighted_tv=float(changes[hand]),actions=[dict(action=names[int(claims[j])],half2=float(p[hand,j]),half4=float(q[hand,j])) for j in actions]))
    history=int(position['history'])
    records.append(dict(root=saved['summary']['index'],last=position['last'],history=position['history'],
        public_actions=[names[i+1] for i in range(69) if history>>i&1],mass=mass,examples=examples))
out=Path('artifacts/pbs_depth_decisions_20261118');out.mkdir(parents=True,exist_ok=True);atomic_json(out/'results.json',records)
print(json.dumps(records[:1],indent=2))
