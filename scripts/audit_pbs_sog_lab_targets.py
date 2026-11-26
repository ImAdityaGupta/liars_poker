"""CPU-only target validity audit; does not compete with the GPU worker."""
import json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_sog_learning_lab import model
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def main():
    torch.set_num_threads(1);d,t,c=game55('cpu');net=model(d,t,c,'small');records=[]
    paths=[OUT/name for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt')]
    paths+=sorted((OUT/'cycles_floor').glob('labels_*.pt'))
    for path in paths:
        rows=torch.load(path,map_location='cpu',weights_only=False);fields={k:[] for k in ('floor_shortfall','floor_fraction','zero_sum','off_compat_fraction','outside_bounds')}
        for start in range(0,len(rows),128):
            rr=rows[start:start+128];x=torch.stack([r['x'] for r in rr]);y=torch.stack([r['y'] for r in rr])
            last=torch.tensor([r['last'] for r in rr]);actor=torch.tensor([r['actor'] for r in rr])
            v=torch.stack([torch.stack((r['v0'],r['v1'])) for r in rr])
            call=torch.stack(net.call_values(last,x,y,actor),1)
            posterior=torch.stack(net.marginals(x,y),1);masses=torch.stack((y@d.T,x@d),1)
            ids=torch.arange(len(rr));short=(call[ids,actor]-v[ids,actor]).clamp_min(0)
            weight=posterior[ids,actor]
            fields['floor_shortfall']+=((short*weight).sum(1)).tolist()
            fields['floor_fraction']+=(((short>1e-3)*weight).sum(1)).tolist()
            fields['zero_sum']+=(v*posterior).sum((1,2)).abs().tolist()
            fields['off_compat_fraction']+=(masses==0).float().mean((1,2)).tolist()
            fields['outside_bounds']+=(v.abs()>1.001).float().mean((1,2)).tolist()
        summary={k:dict(mean=float(torch.tensor(v).mean()),p95=float(torch.tensor(v).quantile(.95)),max=max(v)) for k,v in fields.items()}
        row=dict(file=str(path),n=len(rows),metrics=summary,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        records.append(row);print(json.dumps(row),flush=True)
    (OUT/'target_validity.json').write_text(json.dumps(records,indent=2))

if __name__=='__main__':main()
