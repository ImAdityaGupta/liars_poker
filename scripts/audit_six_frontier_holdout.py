"""CPU-only numerical checks and exact-CALL reference on independent labels."""
import json, math
import torch
from scripts.pbs_six_frontier_study import OUT, SOURCE, atomic


@torch.no_grad()
def main(test_tag='holdout',label_tag='holdout'):
    assert test_tag.replace('_','').isalnum() and label_tag.replace('_','').isalnum()
    torch.set_num_threads(2)
    selection=json.loads((OUT/test_tag/'selection.json').read_text())
    meta=json.loads((SOURCE/'manifest.json').read_text())
    env=torch.load(SOURCE/meta['environment']['file'],map_location='cpu',weights_only=True)
    d,t=env['d'].double(),env['truth'].double();values={}
    for p in (OUT/f'labels/e65536_u512_{label_tag}/rows').glob('*.pt'):
        r=torch.load(p,map_location='cpu',weights_only=False)
        x,y,v0,v1=[r[k].double() for k in ('x','y','v0','v1')]
        m0=y@d.T;m1=x@d;z=(x*m0).sum();v=torch.cat((v0,v1))
        assert float(z)>0 and torch.isfinite(z)
        w=torch.cat((x*m0,y*m1))/z/2
        assert torch.isfinite(v).all() and float(v.abs().max())<1.001
        zero=float(((x*m0*v0).sum()+(y*m1*v1).sum())/z)
        call=d*(1-2*t[:,:,r['last']]);c0=(y@call.T)/m0.clamp_min(1e-30);c1=-(x@call)/m1.clamp_min(1e-30)
        deviation=float(((c0-v0).clamp_min(0)*x*m0).sum()/z)
        assert abs(zero)<3e-5 and deviation<r['gap']+3e-5
        values[r['key']]=dict(zero_sum_error=abs(zero),local_gap=r['gap'],call_deviation=deviation,
            call_mse=float(((v-torch.cat((c0,c1))).square()*w).sum()))
    assert len(values)==selection['unique']
    rows=[values[k] for k in selection['keys']]
    result=dict(passed=True,unique=len(values),draws=len(rows),
        zero_sum_max=max(r['zero_sum_error'] for r in rows),
        local_gap_mean=sum(r['local_gap'] for r in rows)/len(rows),
        local_gap_max=max(r['local_gap'] for r in rows),
        call_only_rmse=math.sqrt(sum(r['call_mse'] for r in rows)/len(rows)),
        note='Exact immediate CALL for both conditional-value heads; no extra search. Local gap checks the frozen teacher game, not full-game exploitability.')
    atomic(OUT/test_tag/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--test-tag',default='holdout');p.add_argument('--label-tag',default='holdout')
    a=p.parse_args();main(a.test_tag,a.label_tag)
