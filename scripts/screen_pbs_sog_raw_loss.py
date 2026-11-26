"""Test fitting before the bounded output projection, keeping inference identical.

Current fitting backpropagates through clipping. Wrong saturated predictions can
therefore receive no useful gradient. Here the regression loss sees baseline +
raw correction; validation and gameplay still use the normal bounded heads.
"""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData,save_model,enforce_actor_call_floor,ActorFloorLeaf
from scripts.pbs_sog import BatchedSOGLeaf
from scripts.run_pbs_sog import atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'raw_loss_status.json',v)
    with (OUT/'raw_loss_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def fit_raw(net,data,steps=8000,log=lambda **v:None,optimizer=None):
    optimizer=optimizer or torch.optim.Adam(net.parameters(),lr=1e-4);tic=time.perf_counter();net.train()
    for step in range(steps+1):
        if step in (0,250,1000,2000,8000) or step==steps:
            log(stage='fit',step=step,seconds=time.perf_counter()-tic,train=data.metrics(net,data.train),valid=data.metrics(net))
        if step==steps:break
        ids=data.train[torch.randint(len(data.train),(min(512,len(data.train)),),device=data.x.device)]
        raw=net.trunk(data.f[ids])+data.baseline[ids]
        loss=(torch.nn.functional.smooth_l1_loss(raw,data.target[ids],reduction='none')*data.weights[ids]).sum(1).mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
    net.eval();return optimizer

def main():
    d,t,c=setup();base=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    extra=torch.load(OUT/'expanded_labels.pt',map_location='cpu',weights_only=False)
    sets=[('base',base),('expanded',base+extra)]
    if (OUT/'query_coverage_labels.pt').exists():sets.append(('coverage',base+extra+torch.load(OUT/'query_coverage_labels.pt',map_location='cpu',weights_only=False)))
    for name,rows in sets:
        for arch in ('small','large'):
            net=model(d,t,c,arch,211101);data=FitData(net,rows);original=data.valid[data.valid<len(base)]
            def event(**v):log(dataset=name,arch=arch,original_valid=data.metrics(net,original),**v)
            fit_raw(net,data,log=event)
            save_model(OUT/f'{arch}_{name}_raw_211101.pt',net,arch,rows=len(rows),loss='raw_huber',valid=data.metrics(net,original))
            with torch.no_grad():
                errors=[];floored=[]
                for ids in original.split(128):
                    pred=data.predict(net,ids);baseline=data.baseline[ids];m0,m1=net.marginals(data.x[ids],data.y[ids]);out=pred.clone()
                    for actor in (0,1):
                        jj=torch.where(data.actor[ids]==actor)[0]
                        if not len(jj):continue
                        out[jj]=torch.cat(enforce_actor_call_floor(tuple(pred[jj].chunk(2,1)),tuple(baseline[jj].chunk(2,1)),(m0[jj],m1[jj]),actor),1)
                    errors.extend(((pred-data.target[ids]).square()*data.posterior[ids]).sum(1).cpu().tolist())
                    floored.extend(((out-data.target[ids]).square()*data.posterior[ids]).sum(1).cpu().tolist())
                log(stage='floor_metric',dataset=name,arch=arch,plain_rmse=(sum(errors)/len(errors))**.5,floor_rmse=(sum(floored)/len(floored))**.5)
                # Production leaf path uses grouped CALL matrices. Validate that
                # wrapping compose applies exactly the intended constraint.
                ids=torch.where((data.last==20)&(data.actor==0))[0][:8]
                if len(ids):
                    x,y=data.x[ids],data.y[ids];last=data.last[ids];wrap=ActorFloorLeaf(net)
                    service=BatchedSOGLeaf(wrap,last,0,16384);p=net.nonterminal(last,x,y,0)
                    target=enforce_actor_call_floor(p,net.call_values(last,x,y,0),net.marginals(x,y),0)
                    for seat,mass in [(0,y@d.T),(1,x@d)]:
                        service.slot=seat;got=service.value(x,y,seat)
                        torch.testing.assert_close(got,target[seat]*mass,rtol=3e-4,atol=3e-10)
                    log(stage='floor_gpu_parity',dataset=name,arch=arch)
                    del service,wrap
            del net,data;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
