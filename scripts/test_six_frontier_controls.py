"""Score frozen pilot coefficients only on fresh, non-pilot random draws."""
from pathlib import Path
import json,math
import numpy as np

OUT=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201'
DATA=OUT/'reports'

def main():
    pilot=json.loads((OUT/'frozen_control_pilot.json').read_text());result=[]
    for policy in ('p6','refit200'):
        for setup in pilot['rows']:
            folder=DATA/f'exact/{policy}/{setup["panel"]}/p{setup["seat"]}'
            if not (folder/'score.json').exists():continue
            score=json.loads((folder/'score.json').read_text());begin=pilot['first_independent_index'];end=score['n']
            if end-begin<8:continue
            rows=[json.loads((folder/f'records/{i:06d}.json').read_text()) for i in range(begin,end)]
            raw=np.array([r['score'] for r in rows])
            x=np.array([[r['controlled']-r['score'],score['frontier_control_mean']-r['start_baseline']] for r in rows])
            estimates={}
            for name,coefficient in (('fixed',[1,1]),('pilot',setup['coefficients'])):
                y=100*(score['exact_terminal_win']+score['tail_mass']*(raw+x@coefficient))
                mean=float(y.mean());se=float(y.std(ddof=1)/math.sqrt(len(y)))
                estimates[name]=dict(win_percent=mean,ci95=[mean-1.96*se,mean+1.96*se],variance=float(y.var(ddof=1)))
            # Keep the pilot cohort's ORIGINAL estimator. Apply its fitted
            # coefficients only to fresh draws. Fixed sample-count weights
            # preserve unbiasedness; no variance-based weights are estimated
            # from these same outcomes.
            first=[json.loads((folder/f'records/{i:06d}.json').read_text()) for i in range(begin)]
            old=100*(score['exact_terminal_win']+score['tail_mass']*(score['frontier_control_mean']+
                np.array([r['controlled']-r['start_baseline'] for r in first])))
            w=begin/end;new_n=end-begin;combined={}
            for name,v in estimates.items():
                mean=w*old.mean()+(1-w)*v['win_percent']
                se=math.sqrt(w*w*old.var(ddof=1)/begin+(1-w)**2*v['variance']/new_n)
                combined[name]=dict(win_percent=float(mean),ci95=[float(mean-1.96*se),float(mean+1.96*se)])
            result.append(dict(policy=policy,panel=setup['panel'],seat=setup['seat'],n=len(rows),
                indices=[begin,end-1],coefficients=setup['coefficients'],estimates=estimates,
                combined_pilot_plus_fresh=combined,
                variance_ratio=estimates['pilot']['variance']/max(1e-20,estimates['fixed']['variance'])))
    payload=dict(rows=result,note='Coefficient validation uses only fresh indices64 onward. Combined estimate retains coefficient1/1 on indices0-63 and applies frozen pilot coefficients only thereafter, with fixed sample-count weights and separate variance estimates. Primary scores are unchanged.')
    (DATA/'independent_control_test.json').write_text(json.dumps(payload,indent=2));print(json.dumps(payload,indent=2))

if __name__=='__main__':main()
