"""Read-only ordinary-replay coverage versus newly exposed opening deviations."""
import collections,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch

torch.set_num_threads(2);started=time.perf_counter()
path=Path('artifacts/pbs_dense_data_20261116/checkpoint.pt')
state=torch.load(path,map_location='cpu',weights_only=False);data=state['replay']['data']
hist=[int(l)|(int(h)<<62) for l,h in zip(data['history_lo'].tolist(),data['history_hi'].tolist())]
groups={}
for i,h in enumerate(hist):
    first=(h&-h).bit_length();ply=h.bit_count();birth=int(data['birth'][i])
    key=(birth,ply);group=groups.setdefault(key,collections.Counter());group[first]+=1
opening=json.loads(Path('artifacts/pbs_opening_audit_20261117/results.json').read_text())
attack=next(r for r in opening['rows'] if r['defender']==1 and r['attacker_decisions']==2)
target=next(r for r in opening['rows'] if r['defender']==0 and r['attacker_decisions']==1)
rows=[]
for first in range(1,70):
    by_group=[dict(cycle=b,ply=p,rows=g[first],total=sum(g.values()),fraction=g[first]/sum(g.values())) for (b,p),g in sorted(groups.items())]
    rows.append(dict(opening=first,n006_selfplay_first_move_probability=target['opening_breakdown'][first-1]['probability'],
        restricted_attacker_probability=attack['attacker_openings'][first-1]['probability'],replay=by_group))
result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),checkpoint_modified_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(path.stat().st_mtime)),
    active=state['active'],replay_rows=len(hist),rows=rows,seconds=time.perf_counter()-started,
    caveat='Replay is latest saved learner, not exactly the fit6 training dataset. Public-opening frequency is only a coverage proxy; PBS ranges also matter. No learned error is measured here.')
Path('artifacts/pbs_opening_audit_20261117/attacked_opening_coverage.json').write_text(json.dumps(result,indent=2))
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));print(json.dumps(rows[:2],indent=2))
