"""Small saved-data audits; no solver or production state changes."""
import json
from collections import Counter
import numpy as np
from scripts.pbs_six_frontier_study import OUT,atomic
from scripts.label_six_frontier import inputs

def run():
    rows=inputs();counts=Counter(r['last'] for r in rows)
    data=dict(unique=len(rows),kind=dict(Counter(r['kind'] for r in rows)),
        split=dict(Counter(r['family'] for r in rows)),claims=dict(sorted(counts.items())))
    cv=[]
    for panel in ('N0','N2'):
        for seat in (0,1):
            old=OUT/f'eval/six2580/{panel}/records'
            new=OUT/f'eval/six2580_matrixcv/{panel}/records'
            pairs=[]
            for p in sorted(new.glob(f'p{seat}_*.json')):
                if not (old/p.name).exists():continue
                a=json.loads((old/p.name).read_text());b=json.loads(p.read_text())
                assert a['actions']==b['actions'] and abs(a['score']-b['score'])<1e-9
                pairs.append((a,b))
            if len(pairs)>1:
                a=np.array([p[0]['controlled'] for p in pairs]);b=np.array([p[1]['controlled'] for p in pairs])
                cv.append(dict(panel=panel,seat=seat,n=len(pairs),
                    old_variance=float(a.var(ddof=1)),new_variance=float(b.var(ddof=1)),
                    variance_ratio=float(a.var(ddof=1)/b.var(ddof=1)),paths_identical=True))
    result=dict(data=data,scoring=cv);atomic(OUT/'audit.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':run()
