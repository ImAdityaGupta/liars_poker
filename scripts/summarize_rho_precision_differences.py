"""Read saved score blocks only; paired late-solve comparisons and timing."""
from pathlib import Path
import json
import numpy as np
root=Path('artifacts/cfr69_rho_tensor_precision_20261028')
def samples(tag,mode='direct',limit=None):
    parts=[];n=0
    for p in sorted((root/tag/mode).glob('scores_*.npy')):
        parts.append(np.load(p));n+=len(parts[-1])
        if limit and n>=limit:break
    x=np.concatenate(parts)
    return x[:limit] if limit else x
def delta(a,b):
    n=min(len(a),len(b));x=a[:n]-b[:n];m=float(x.mean());h=float(1.96*x.std(ddof=1)/np.sqrt(n))
    return dict(mean=m,ci95=[m-h,m+h],games=n)
final=samples('rho07_ext_05000',limit=1048576)
result={'late_cfr':{str(i):delta(final,samples(f'rho07_ext_{i:05d}')) for i in (2000,3000,4000,4500)}}
result['rho07_minus_rho06']=delta(samples('rho07','optimized'),samples('rho06','optimized'))
trace=Path('artifacts/cfr69_rho07_extended_20261028/solve_rho07/updates.jsonl')
if trace.exists():result['last_updates']=[json.loads(x) for x in trace.read_text().splitlines()[-3:]]
for tag in ('M10+B','Mu11+S1'):
    folder=Path('artifacts/cfr69_m_tensor_precision_20261028')/tag
    result[tag]={n:json.loads((folder/n).read_text()) for n in ('validation.json','batch_sweep.json')}
print(json.dumps(result,indent=2))
