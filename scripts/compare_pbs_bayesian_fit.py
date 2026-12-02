"""Match loss, sampling, steps and seeds before attributing a structural gain."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,dataset,atomic,event,clean,read
from scripts.pbs_bayesian_leaf import BayesianLeaf
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_context_m import continuation_parts
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def evaluate(net,data):
    metrics={k:ds.metrics(net,ds.valid) for k,ds in data.items()}
    ds=data['range_panel'];families={}
    for i in ds.valid.cpu().tolist():families.setdefault(ds.rows[i]['anchor'],{})[ds.rows[i]['variant']]=i
    pairs=[(v[0],v[k]) for v in families.values() for k in (1,2,3) if 0 in v and k in v]
    ia,ib=torch.tensor(pairs,device=ds.x.device).unbind(1)
    def pred(ix):return net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
    err=pred(ib)-pred(ia)-ds.target[ib]+ds.target[ia]
    w=(ds.posterior[ia]+ds.posterior[ib])*.5
    metrics['range_panel']['sensitivity_rmse']=float((err.square()*w).sum(1).mean().sqrt())
    return metrics


def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach()
    data=dataset(d,OUT/'broader_data/rows.pt');data.pop('expanded')
    folder=OUT/'matched_bayesian';folder.mkdir(exist_ok=True);results={}
    atomic(folder/'recipe.json',dict(steps=8000,seeds=[261126,271126,281126],lr=.0003,
        loss='MSE, mixed uniform/posterior',batch_per_dataset=32,anchor_regularizer=.001,
        selection='Mean original frontier and range-panel held-out posterior RMSE',inner_updates=64,
        caveat='Fixed-profile gradient for two-sided game; fresh holdout not used for checkpoint selection.'))
    for seed in (261126,271126,281126):
        for kind,aux in [('dense',False),('dense',True),('game',False),('game',True)]:
            name=f'{kind}_aux{int(aux)}_seed{seed}';torch.manual_seed(seed)
            gen=torch.Generator(device=d.device).manual_seed(seed+99)
            if kind=='game':net=BayesianLeaf(d,t,base,updates=64)
            else:
                net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
            opt=torch.optim.Adam(net.parameters(),lr=.0003);best=None;curve=[];start=time.perf_counter()
            for step in range(8001):
                if step in (0,500,2000,4000,8000):
                    m=evaluate(net,data);score=(m['frontier']['weighted_rmse']+m['range_panel']['weighted_rmse'])/2
                    row=dict(step=step,selection=score,metrics=m,seconds=time.perf_counter()-start)
                    curve.append(row);event(stage='matched_bayesian_fit',arm=name,target=8000,**row)
                    if best is None or score<best['selection']:
                        best=row
                        # Only one file per arm; no optimizer or redundant tensors.
                        if seed==261126:
                            state={k:v.detach().cpu() for k,v in net.state_dict().items()}
                            torch.save(dict(kind=kind,updates=64,seed=seed,step=step,state=state),folder/f'{name}.pt')
                    results[name]=dict(best=best,curves=curve)
                    atomic(OUT/'matched_bayesian.json',results)
                if step==8000:break
                parts=[]
                for ds in data.values():
                    ix=ds.train[torch.randint(len(ds.train),(32,),device=d.device,generator=gen)]
                    parts.append([getattr(ds,k)[ix] for k in ('last','x','y','actor','target','weights')])
                last,x,y,actor,target,w=[torch.cat(v) for v in zip(*parts)]
                if kind=='game':
                    pred,detail=net.predict(last,x,y,actor,details=True)
                    qc,qm=detail['call'],detail['continue_value'];matrix=net.experts
                else:
                    pred,qc,qm=continuation_parts(net,last,x,y,actor)
                    matrix=(net.call_utility+net.correction).clamp(-1,1)[:,None]
                loss=((pred-target).square()*w).sum(1).mean()+.001*(matrix-base[:,None]).square().mean()
                if aux:
                    h=len(d);ta=torch.where(actor[:,None]==0,target[:,:h],target[:,h:])
                    wa=torch.where(actor[:,None]==0,w[:,:h],w[:,h:])
                    loss+=.5*((ta-qm).clamp_min(0).square()*wa*(ta>qc+.02)).sum(1).mean()
                assert bool(torch.isfinite(loss))
                opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
                with torch.no_grad():
                    if kind=='game':net.experts.clamp_(-1,1)
                    else:net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
            if kind=='game':net.clear()
            del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Matched two-sided versus dense fitting screen complete; no production policy changed.'))
    event(stage='matched_bayesian_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'matched_bayesian_launch.json');assert not(old and same(old))
        assert read(OUT/'queue.json').get('stage')=='complete'
        with (OUT/'matched_bayesian.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.compare_pbs_bayesian_fit'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'matched_bayesian_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            atomic(OUT/'queue.json',dict(stage='matched_bayesian',note='Matched losses and three seeds: single M versus tiny two-sided continuation game.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
