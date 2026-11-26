"""Cheap envelope-consistency diagnostic for learned counterfactual heads.

For an exact differentiable subgame value, the conditional value heads are
derivatives of the unnormalized public value with respect to the two reach
factors (opposite sign for P2). Zero-sum projection alone does not ensure this.
This diagnoses a necessary local relation, not accuracy or a Nash certificate.
"""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,diverse_rows
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def main():
    d,t,c=setup();rows=diverse_rows(torch.load(OUT/'query_coverage_labels.pt',map_location='cpu',weights_only=False),128,seed=48)
    tags=['call','small_211101','small_expanded_211101','small_coverage_211101','small_coverage_raw_211101','large_coverage_raw_211101']
    for tag in tags:
        if tag=='call':net=model(d,t,c,'small')
        else:
            if not (OUT/f'{tag}.pt').exists():continue
            state=torch.load(OUT/f'{tag}.pt',map_location='cpu',weights_only=False);net=model(d,t,c,state['arch'],state=state['model'])
        net.requires_grad_(False);errors=[];raw_errors=[];cf_errors=[]
        for begin in range(0,len(rows),16):
            rr=rows[begin:begin+16]
            # An infinitesimal full-support perturbation avoids interpreting an
            # arbitrary derivative convention exactly on a zero-reach face.
            x=torch.stack([r['x'] for r in rr]).to(d)*.9999+.0001/len(d)
            y=torch.stack([r['y'] for r in rr]).to(d)*.9999+.0001/len(d)
            x.requires_grad_(True);y.requires_grad_(True)
            last=torch.tensor([r['last'] for r in rr],device=d.device);actor=torch.tensor([r['actor'] for r in rr],device=d.device)
            cf=net.counterfactual(last,x,y,actor);public=(x*cf[0]).sum()
            grad=torch.autograd.grad(public,(x,y));mass=(y@d.T,x@d)
            with torch.no_grad():
                discrepancy=torch.cat(((grad[0]-cf[0])/mass[0].clamp_min(1e-30),(-grad[1]-cf[1])/mass[1].clamp_min(1e-30)),1)
                weights=torch.cat(net.marginals(x,y),1)/2
                errors.extend((discrepancy.square()*weights).sum(1).cpu().tolist())
                raw_errors.extend(discrepancy.square().mean(1).cpu().tolist())
                direct=torch.cat((grad[0]-cf[0],-grad[1]-cf[1]),1)
                weight=.5/(2*len(d))+.25*torch.cat((x,y),1)
                scale=(torch.cat(mass,1).square()*weight).sum(1).clamp_min(1e-30)
                cf_errors.extend(((direct.square()*weight).sum(1)/scale).cpu().tolist())
            del x,y,cf,grad,public,mass,discrepancy
        row=dict(stage='envelope',model=tag,n=len(rows),posterior_rms=(sum(errors)/len(errors))**.5,
            uniform_hand_rms=(sum(raw_errors)/len(raw_errors))**.5,relative_cf_rms=(sum(cf_errors)/len(cf_errors))**.5,
            full_support_mixture=.0001,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        if tag=='call':assert row['posterior_rms']<1e-4,row
        print(json.dumps(row),flush=True)
        with (OUT/'value_consistency_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        del net;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
