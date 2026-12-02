"""Paired policy-change diagnostics from saved IID residual records only."""
from pathlib import Path
import json, math
import numpy as np

DATA=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201/reports'

def values(folder,n):
    score=json.loads((folder/'score.json').read_text())
    records=[json.loads((folder/f'records/{i:06d}.json').read_text()) for i in range(n)]
    residual=np.array([r['controlled']-r['start_baseline'] for r in records])
    z=score['exact_terminal_win']+score['tail_mass']*(score['frontier_control_mean']+residual)
    return z,records

def main():
    result=[]
    for panel in ('N0','N2'):
        seats=[]
        for seat in (0,1):
            old=DATA/f'exact/p6/{panel}/p{seat}';new=DATA/f'exact/refit200/{panel}/p{seat}'
            if not (new/'score.json').exists():continue
            n=min(json.loads((p/'score.json').read_text())['n'] for p in (old,new))
            if n<2:continue
            a,ar=values(old,n);b,br=values(new,n)
            assert all(x['seed']==y['seed'] and x['index']==y['index'] for x,y in zip(ar,br))
            delta=100*(b-a);se=float(delta.std(ddof=1)/math.sqrt(n));mean=float(delta.mean())
            seats.append(dict(seat=seat,n=n,source_percent=float(100*a.mean()),refit_percent=float(100*b.mean()),
                difference_pp=mean,se_pp=se,ci95=[mean-1.96*se,mean+1.96*se],
                paired_variance=float(delta.var(ddof=1)),independent_variance=float(1e4*(a.var(ddof=1)+b.var(ddof=1)))))
        row=dict(panel=panel,seats=seats)
        if len(seats)==2:
            mean=sum(s['difference_pp'] for s in seats)/2;se=math.hypot(*(s['se_pp'] for s in seats))/2
            row.update(balanced_difference_pp=mean,balanced_ci95=[mean-1.96*se,mean+1.96*se])
        result.append(row)
    out=dict(rows=result,note='Common random numbers, independently weighted exact prefixes. Matched first n residual draws per seat. Own-D1 panels use different target-specific attackers; this is not a fixed-opponent improvement estimate.')
    (DATA/'paired_policy_change.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
