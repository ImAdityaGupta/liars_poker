"""Compare fitting and production leaf arithmetic on identical saved rows."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FloorFitData,ActorFloorLeaf
from scripts.pbs_sog import BatchedSOGLeaf
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def summary(a,b):
    v=(a-b).abs();i=v.argmax().item();ix=list(torch.unravel_index(torch.tensor(i),v.shape))
    ix=tuple(int(j) for j in ix)
    return dict(max=float(v.max()),mean=float(v.mean()),ix=ix,a=float(a[ix]),b=float(b[ix]))

@torch.no_grad()
def main():
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    net=model(d,t,c,'messages',211101);data=FloorFitData(net,rows);results=[]
    for actor in (0,1):
        ids=torch.where(data.actor==actor)[0][:32]
        rx,ry,last=data.x[ids],data.y[ids],data.last[ids];x,y=valid_range(rx),valid_range(ry)
        mass0,mass1=y@d.T,x@d;m0,m1=normalize(x*mass0),normalize(y*mass1)
        exact=net.call_values(last,x,y,actor)
        grouped0=torch.empty_like(x);grouped1=torch.empty_like(y)
        for claim in last.unique().tolist():
            ii=torch.where(last==claim)[0];u=net.call_payoff[claim]
            grouped0[ii]=(1-2*actor)*(y[ii]@u.T)/mass0[ii].clamp_min(1e-30)
            grouped1[ii]=-(1-2*actor)*(x[ii]@u)/mass1[ii].clamp_min(1e-30)
        fs=net.feature_parts(last,x,y,actor,m0,m1,grouped0,grouped1)
        entry=dict(actor=actor,last=last.tolist(),raw_sums=[rx.sum(1).tolist(),ry.sum(1).tolist()],
                   features=summary(fs,data.f[ids]),marginals=[summary(m0,2*data.posterior[ids,:net.h]),summary(m1,2*data.posterior[ids,net.h:])],
                   baseline0=summary(exact[0],grouped0),baseline1=summary(exact[1],grouped1),
                   saved_baseline=summary(torch.cat(exact,1),data.baseline[ids]),raw_max=float(net.trunk(fs).abs().max()))
        expected=data.predict(net,ids).chunk(2,1)
        for cb in (False,True):
            service=BatchedSOGLeaf(ActorFloorLeaf(net),last,actor,256,call_batch=cb)
            for seat,mass in [(0,ry@d.T),(1,rx@d)]:
                service.slot=seat;got=service.value(rx,ry,seat)
                entry[f'cf_{cb}_{seat}']=summary(got,expected[seat]*mass)
        results.append(entry)
    (OUT/'inference_parity_diagnosis.json').write_text(json.dumps(results,indent=2))
    print(json.dumps(results),flush=True)
if __name__=='__main__':main()
