"""Finite matched fitting study of value-head envelope consistency.

This is a hypothesis test, not a new production architecture. All candidates
start cold, see the same saved labels, and retain the same inference network.
The optional penalty asks the conditional heads to agree with derivatives of
their own public value. It does not impose concavity or guarantee equilibrium.
"""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData,save_model
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'envelope_fit_status.json',v)
    with (OUT/'envelope_fit_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def envelope_loss(net,last,x,y,actor,create_graph):
    # The positive perturbation is confined to this diagnostic regularizer;
    # the supervised loss still uses the original, unmodified PBS inputs.
    x=(x*.9999+.0001/x.shape[1]).detach().requires_grad_(True)
    y=(y*.9999+.0001/y.shape[1]).detach().requires_grad_(True)
    cf=net.counterfactual(last,x,y,actor)
    grad=torch.autograd.grad((x*cf[0]).sum(),(x,y),create_graph=create_graph)
    masses=y@net.deal.T,x@net.deal
    delta=torch.cat((grad[0]-cf[0],-grad[1]-cf[1]),1)
    mass=torch.cat(masses,1)
    # Penalize counterfactual error in its original scale. Dividing each hand
    # by its compatibility mass can make a virtually impossible hand dominate
    # the objective. Normalize the aggregate by the corresponding mass norm.
    weights=(.5/(2*x.shape[1])+.25*torch.cat((x,y),1)).detach()
    scale=(mass.square()*weights).sum(1).detach().clamp_min(1e-30)
    return ((delta.square()*weights).sum(1)/scale).mean()

def main(a):
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    data=FitData(model(d,t,c,'small'),rows);original=data.valid[data.valid<1024]
    probe=data.valid[:64]
    for strength in map(float,a.weights.split(',')):
        net=model(d,t,c,'small',211101);optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
        baseline_check=float(envelope_loss(net,data.last[probe],data.x[probe],data.y[probe],data.actor[probe],False).detach())
        assert baseline_check<1e-8,baseline_check
        start=time.perf_counter();last_penalty=0.
        for step in range(a.steps+1):
            if step in (0,250,1000,2000,4000,8000) or step==a.steps:
                metric=float(envelope_loss(net,data.last[probe],data.x[probe],data.y[probe],data.actor[probe],False).detach())**.5
                with torch.no_grad():
                    correction=float(((data.predict(net,probe)-data.baseline[probe]).square()*data.posterior[probe]).sum(1).mean().sqrt())
                log(stage='fit',strength=strength,step=step,steps=a.steps,seconds=time.perf_counter()-start,
                    train=data.metrics(net,data.train),original_valid=data.metrics(net,original),valid=data.metrics(net),
                    relative_cf_envelope_rms=metric,correction_rms=correction,last_training_penalty=last_penalty)
            if step==a.steps:break
            ids=data.train[torch.randint(len(data.train),(512,),device=d.device)]
            raw=net.trunk(data.f[ids])+data.baseline[ids]
            loss=(torch.nn.functional.smooth_l1_loss(raw,data.target[ids],reduction='none')*data.weights[ids]).sum(1).mean()
            if strength:
                jj=ids[:a.penalty_batch]
                penalty=envelope_loss(net,data.last[jj],data.x[jj],data.y[jj],data.actor[jj],True)
                loss=loss+strength*penalty
                if step%250==0:last_penalty=float(penalty.detach())
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
        tag=f'small_envelope{strength:g}_{a.steps}_211101'
        save_model(OUT/f'{tag}.pt',net,'small',rows=len(rows),steps=a.steps,penalty=strength,valid=data.metrics(net,original))
        del net,optimizer;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--weights',default='0,0.1,1');p.add_argument('--steps',type=int,default=4000)
    p.add_argument('--penalty-batch',type=int,default=32)
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
