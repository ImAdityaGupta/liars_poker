"""Cold fit of a restricted fixed-payoff leaf model on the same saved labels."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData
from scripts.pbs_sog_matrix_value import MatrixValue,MatrixSearch,ChoiceMatrixValue,ChoiceMatrixSearch,ChoiceMatrixLeaf
from scripts.run_pbs_sog import atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
NAME='matrix_fit'

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/(NAME+'_status.json'),v)
    with (OUT/(NAME+'_events.jsonl')).open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

@torch.no_grad()
def metric(net,data,ids):
    err=[]
    for ix in ids.split(128):
        v=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix])
        err.extend(((v-data.target[ix]).square()*data.posterior[ix]).sum(1).cpu().tolist())
    return (sum(err)/len(err))**.5

def main(a):
    global NAME
    NAME='matrix_choice_fit' if a.choice else 'matrix_fit'
    d,t,c=setup();rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    data=FitData(model(d,t,c,'small'),rows);original=data.valid[data.valid<1024]
    net=(ChoiceMatrixValue if a.choice else MatrixValue)(d,t);optimizer=torch.optim.Adam(net.parameters(),lr=a.lr);start=time.perf_counter()
    for step in range(a.steps+1):
        if step in (0,250,1000,2000,4000) or step==a.steps:
            log(stage='fit',step=step,steps=a.steps,lr=a.lr,seconds=time.perf_counter()-start,
                train=metric(net,data,data.train),original_valid=metric(net,data,original),valid=metric(net,data,data.valid))
        if step==a.steps:break
        ix=data.train[torch.randint(len(data.train),(128,),device=d.device)]
        raw=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(raw,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()
        loss=loss+a.ridge*net.correction.square().mean()
        assert torch.isfinite(loss)
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
    arch='matrix_choice' if a.choice else 'matrix'
    net.prepare();save(OUT/f'{arch}_{a.steps}_211101.pt',dict(arch=arch,model={'correction':net.correction.detach().cpu()},
        valid=dict(weighted_rmse=metric(net,data,original)),steps=a.steps,lr=a.lr,ridge=a.ridge))
    del data,optimizer;gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():
        if a.choice:
            lasts=torch.tensor([2,10,30,60],device=d.device)
            x=torch.rand(4,len(d),device=d.device);x=x/x.sum(1,keepdim=True)
            y=torch.rand_like(x);y=y/y.sum(1,keepdim=True);errors=[]
            for actor in (0,1):
                v=net.predict(lasts,x,y,torch.full_like(lasts,actor)).chunk(2,1)
                masses=(y@d.T,x@d);leaf=ChoiceMatrixLeaf(net,lasts,actor)
                for seat in (0,1):
                    err=float((leaf.value(x,y,seat)/masses[seat]-v[seat]).abs().max());errors.append(err)
                    assert err<3e-6
                assert float(((v[0]*x*masses[0]).sum(1)+(v[1]*y*masses[1]).sum(1)).abs().max())<1e-7
            log(stage='gpu_parity',max_conditional_error=max(errors))
        x=d.new_full((1,len(d)),1/len(d));q=(ChoiceMatrixSearch if a.choice else MatrixSearch)(d,t,net,updates=1024).solve(0,x,x)
        log(stage='opening',**q.metrics)
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=4000);p.add_argument('--lr',type=float,default=.003);p.add_argument('--ridge',type=float,default=.001);p.add_argument('--choice',action='store_true')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
