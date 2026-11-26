"""Bounded capacity test of a learned two-player continuation game."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData
from scripts.pbs_sog_bayesian_choice import BayesianMatrixValue,BayesianChoiceEngine
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs_sog import atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    atomic(OUT/'bayesian_matrix_status.json',v)
    with (OUT/'bayesian_matrix_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


@torch.no_grad()
def metric(net,data,ids):
    errors=[]
    for ix in ids.split(32):
        v=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix])
        errors.extend(((v-data.target[ix]).square()*data.posterior[ix]).sum(1).cpu().tolist())
    return (sum(errors)/len(errors))**.5


def main(a):
    d,t,c=setup();torch.manual_seed(2111216);rows=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        rows.extend(torch.load(OUT/name,map_location='cpu',weights_only=False))
    data=FitData(model(d,t,c,'small'),rows);original=data.valid[data.valid<1024]
    net=BayesianMatrixValue(d,t,fit_updates=a.inner_updates)
    # Add opponent choice around the established one-sided model; this isolates
    # representational capacity instead of conflating it with cold fitting time.
    state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
    with torch.no_grad():
        net.correction.copy_(state['model']['correction'].to(d)[:,None])
        net.correction.add_(torch.randn_like(net.correction)*.03);net.prepare()
        tiny=GSGTree(t.shape[-1],65,0,d.device,2);x=d.new_full((1,len(d)),1/len(d));results=[]
        for graph in (False,True):
            e=BayesianChoiceEngine(tiny,d,t,net=net,graph=graph);e.compile(x,x);e.advance(64)
            results.append([v.clone() for v in (*e.p,*e.inner_p,*e.inner_sum,*e.inspect()[2],*e.inspect()[3])]);e.close()
        for u,v in zip(*results):torch.testing.assert_close(u,v,rtol=2e-5,atol=2e-7)
        log(stage='graph_parity',passed=True)
        del results,e;gc.collect();torch.cuda.empty_cache()
    opt=torch.optim.Adam(net.parameters(),lr=a.lr);start=time.perf_counter();completed=0
    for step in range(a.steps+1):
        if step in (0,100,500,1000,2000) or step==a.steps:
            log(stage='fit',step=step,inner_updates=a.inner_updates,seconds=time.perf_counter()-start,
                train=metric(net,data,data.train[:512]),original_valid=metric(net,data,original),valid=metric(net,data,data.valid),
                parameters=sum(p.numel() for p in net.parameters()))
        if step==a.steps or time.perf_counter()-start>a.seconds:break
        ix=data.train[torch.randint(len(data.train),(a.batch,),device=d.device)]
        raw=net.predict(data.last[ix],data.x[ix],data.y[ix],data.actor[ix],bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(raw,data.target[ix],reduction='none')*data.weights[ix]).sum(1).mean()
        loss=loss+.001*net.correction.square().mean();assert torch.isfinite(loss)
        opt.zero_grad(set_to_none=True);loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.);assert torch.isfinite(norm)
        opt.step();completed=step+1
    net.requires_grad_(False);net.prepare();results={}
    for updates in (a.inner_updates,128):
        net.fit_updates=updates;results[updates]=metric(net,data,original)
        log(stage='final_metric',inner_updates=updates,original_valid=results[updates],steps=completed)
    save(OUT/f'bayesian_matrix_{a.tag}.pt',dict(arch='bayesian_matrix',model={'correction':net.correction.cpu()},
        steps=completed,config=vars(a),valid=results,initial='matrix_choice_4000_211101 plus .03 perturbation'))
    log(stage='complete',seconds=time.perf_counter()-start,steps=completed,valid=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2000);p.add_argument('--seconds',type=int,default=600)
    p.add_argument('--inner-updates',type=int,default=16);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--lr',type=float,default=.001);p.add_argument('--tag',default='warm_capacity')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
