"""Freeze optional variance-control coefficients using source-only pilot data.

Primary scores keep coefficients one. These coefficients may be applied only
to indices beyond the source pilot, including for a different target policy:
source/refit comparisons reuse random numbers at matching indices.
"""
from pathlib import Path
import json,time
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201'
DATA=OUT/'reports'

def fit(x,y):
    xx=x-x.mean(0);yy=y-y.mean()
    cov=xx.T@xx/max(1,len(y)-1);rhs=xx.T@yy/max(1,len(y)-1)
    ridge=max(float(np.trace(cov)),1e-10)*.01
    return np.clip(-np.linalg.solve(cov+ridge*np.eye(2),rhs),-2,2)

def main():
    dest=OUT/'frozen_control_pilot.json'
    if dest.exists():raise RuntimeError('Pilot coefficients already frozen; do not retune after target results')
    result=[]
    for panel in ('N0','N2'):
        for seat in (0,1):
            folder=DATA/f'exact/p6/{panel}/p{seat}'
            score=json.loads((folder/'score.json').read_text());n=score['n']
            rows=[json.loads((folder/f'records/{i:06d}.json').read_text()) for i in range(n)]
            raw=np.array([r['score'] for r in rows])
            x=np.array([[r['controlled']-r['score'],score['frontier_control_mean']-r['start_baseline']] for r in rows])
            coefficient=fit(x,raw);fixed=raw+x.sum(1);cv=raw.copy()
            for fold in range(4):
                held=np.arange(n)%4==fold;cc=fit(x[~held],raw[~held]);cv[held]+=x[held]@cc
            result.append(dict(panel=panel,seat=seat,pilot_n=n,coefficients=coefficient.tolist(),
                fixed_variance=float(fixed.var(ddof=1)),crossfit_variance=float(cv.var(ddof=1)),
                crossfit_variance_ratio=float(cv.var(ddof=1)/max(1e-20,fixed.var(ddof=1))),
                pilot_only_estimate_shift_pp=float(100*score['tail_mass']*(cv.mean()-fixed.mean()))))
    payload=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),rows=result,
        recipe='Source-only64-path pilots; ridge1% of covariance trace, coefficient cap[-2,2], exploratory4-fold assessment.',
        first_independent_index=64,
        constraint='Use only indices>=64 for an independent coefficient test. Source/refit reuse common random numbers at matching indices, so refit indices0-63 are not independent of this pilot. Main reporting remains coefficient1.')
    dest.write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
