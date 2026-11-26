import argparse,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
p=argparse.ArgumentParser();p.add_argument('--a',default='small_coverage_211101');p.add_argument('--b',default='small_coverage_211101_floor')
p.add_argument('--a-round',type=int,default=None);p.add_argument('--b-round',type=int,default=None)
p.add_argument('--output',default='floor_paired_gain.json');args=p.parse_args()
s=json.loads((OUT/'summary.json').read_text());a=args.a;b=args.b
if b in s['trajectories']:
    gains=[];variances=[];report={}
    for seat in (0,1):
        old={r['index']:r['controlled'] for r in s['trajectories'][a] if r['seat']==seat and (args.a_round is None or r.get('round',-1)==args.a_round)}
        new={r['index']:r['controlled'] for r in s['trajectories'][b] if r['seat']==seat and (args.b_round is None or r.get('round',-1)==args.b_round)}
        ids=sorted(set(old)&set(new));diff=100*np.array([new[i]-old[i] for i in ids])
        mean=float(diff.mean());var=float(diff.var(ddof=1)/len(diff));half=1.96*math.sqrt(var)
        report[f'P{seat+1}']={'n':len(ids),'gain_pp':mean,'ci95':[mean-half,mean+half]}
        gains.append(mean);variances.append(var)
    mean=sum(gains);half=1.96*math.sqrt(sum(variances))
    report['gap_reduction_pp']={'estimate':mean,'ci95':[mean-half,mean+half]}
    report.update(reference=a,candidate=b,reference_round=args.a_round,candidate_round=args.b_round)
    print(json.dumps(report,indent=2));(OUT/args.output).write_text(json.dumps(report,indent=2))
