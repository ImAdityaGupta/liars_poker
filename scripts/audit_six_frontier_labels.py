"""CPU audits of reach augmentation and fresh value-vector consistency."""
import json
from collections import Counter,defaultdict
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.label_six_frontier import inputs

@torch.no_grad()
def main():
    torch.set_num_threads(4);rows=inputs(OUT/'inputs_expanded.pt')
    meta=json.loads((SOURCE/'manifest.json').read_text());env=torch.load(SOURCE/meta['environment']['file'],weights_only=True)
    d,t=env['d'].double(),env['truth'].double();labels=[];by=defaultdict(list)
    for p in (OUT/'labels/e65536_u512/rows').glob('*.pt'):
        r=torch.load(p,weights_only=False);x,y=r['x'].double(),r['y'].double();m0=y@d.T;m1=x@d;z=(x*m0).sum()
        v0,v1=r['v0'].double(),r['v1'].double();weights=torch.cat((x*m0,y*m1))/z/2
        zero=float(((x*m0*v0).sum()+(y*m1*v1).sum())/z)
        call=d*(1-2*t[:,:,r['last']]);c0=(y@call.T)/m0.clamp_min(1e-30);c1=-(x@call)/m1.clamp_min(1e-30)
        deviation=float(((c0-v0).clamp_min(0)*x*m0).sum()/z)
        assert abs(zero)<3e-5,(r['key'],'zero sum',zero)
        assert deviation<r['gap']+3e-5,(r['key'],'call deviation',deviation,r['gap'])
        assert float(torch.cat((v0,v1)).abs().max())<1.001
        row=dict(claim=r['last'],kind=r['kind'],split=r['family'],gap=r['gap'],zero_sum_error=abs(zero),
            call_deviation=deviation,call_rmse=float(((torch.cat((v0-c0,v1-c1))).square()*weights).sum().sqrt()))
        labels.append(row);by[r['last']].append(row)
    summary=dict(label_count=len(labels),input_count=len(rows),donor_distances=dict(Counter(
        r.get('donor_hand_distance') for r in rows if r['kind'] in ('x','y'))),
        zero_sum_max=max((r['zero_sum_error'] for r in labels),default=None),
        gap_mean=float(np.mean([r['gap'] for r in labels])) if labels else None,
        gap_max=max((r['gap'] for r in labels),default=None),
        claims=[dict(claim=k,n=len(rr),gap_mean=float(np.mean([r['gap'] for r in rr])),
            call_rmse=float(np.mean([r['call_rmse'] for r in rr]))) for k,rr in sorted(by.items())])
    atomic(OUT/'labels_audit.json',summary);print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
