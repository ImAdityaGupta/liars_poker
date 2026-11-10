"""Read completed artifacts and saved samples; no training or evaluation."""
import json
from pathlib import Path
import numpy as np

root=Path('artifacts/cfr69_rho07_5k_diagnostic_20261028')
old=Path('artifacts/cfr69_rho_tensor_precision_20261028')
def read(p):return json.loads(p.read_text())
folder=root/'replay/rho07_ext_05000/optimized'
metrics=read(folder/'metrics.json')
assert metrics['status']=='complete' and metrics['games']==4194304
result={k:read(root/f'{k}.json') for k in ('status','config','metrics')}
result['optimization']=read(root/'optimized_early/optimization.json')
result['parity']=read(folder/'parity.json')
result['column_timing']=json.loads((root/'continuation_column.log').read_text().splitlines()[-1])
result['events']=[json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
result['paired_differences']={}
for tag in ('R06','rho06','rho07'):
    other=old/tag/'optimized';m=read(other/'metrics.json')
    assert m['games']==metrics['games'] and m['seed']==metrics['seed'] and m['method']==metrics['method']
    n=0;total=0.;squares=0.
    for p in sorted(folder.glob('scores_*.npy')):
        a=np.load(p).astype(np.float64);b=np.load(other/p.name).astype(np.float64)
        assert a.shape==b.shape
        x=a-b;n+=x.size;total+=float(x.sum());squares+=float(np.square(x).sum())
    assert n==metrics['games']
    mean=total/n;half=1.96*np.sqrt((squares-total*total/n)/(n-1)/n)
    result['paired_differences'][tag]=dict(mean=mean,ci95=[mean-half,mean+half],games=n)
out=root/'final_report_evidence.json';out.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(status=result['status']['status'],score=metrics['p2_win'],paired=result['paired_differences'],parity=result['parity']),indent=2))
