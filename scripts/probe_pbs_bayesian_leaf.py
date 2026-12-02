"""Finite checks, capacity and generalization test of a tiny continuation game."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,dataset,atomic,event,clean,read
from scripts.pbs_bayesian_leaf import BayesianLeaf,profile_values
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_m_refit import MatrixData
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def checks(d,t,original):
    torch.manual_seed(261126);h=len(d);base=(original.call_utility+original.correction).clamp(-1,1)
    net=BayesianLeaf(d,t,base,updates=128,noise=0)
    x=torch.rand(16,h,device=d.device);y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    last=torch.arange(16,device=d.device)*3;actor=torch.arange(16,device=d.device)%2
    pred,info=net.predict(last,x,y,actor,details=True)
    ref=original.predict(last,x,y,actor)
    # Identical response modes must collapse to the original CALL/M game.
    torch.testing.assert_close(pred,ref,atol=3e-6,rtol=3e-5)
    equal_error=float((pred-ref).abs().max())
    net.clear();net.experts.add_(.1*torch.randn_like(net.experts));net.experts.clamp_(-1,1)
    pred,info=net.predict(last,x,y,actor,details=True)
    post=torch.cat((x*(y@d.T),y*(x@d)),1);zero=(pred*post).sum(1)/post.sum(1)
    assert float(zero.abs().max())<3e-6
    torch.testing.assert_close(pred,net.predict(last,x*7,y*.13,actor),atol=5e-6,rtol=5e-5)
    torch.testing.assert_close(pred,net.predict(last,y,x,1-actor).view(-1,2,h).flip(1).flatten(1),atol=5e-6,rtol=5e-5)
    # Check graph against eager and against an independently materialized profile.
    e=BayesianLeaf(d,t,base,updates=128,graph=False);e.load_state_dict(net.state_dict())
    torch.testing.assert_close(pred,e.predict(last,x,y,actor),atol=5e-6,rtol=5e-5)
    own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
    pa,pb=net.solvers[16].solve(net.call_utility[last]*d,net.experts[last]*d,own,other)
    payoff=pa[:,:,0,None]*net.call_utility[last]+pa[:,:,1,None]*(net.experts[last,0]*pb[:,None,:,0]+net.experts[last,1]*pb[:,None,:,1])
    va=(payoff*d*other[:,None]).sum(-1)/(other@d.T).clamp_min(1e-30)
    vo=-(payoff*d*own[:,:,None]).sum(1)/(own@d).clamp_min(1e-30)
    direct=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
    torch.testing.assert_close(pred,direct,atol=5e-6,rtol=5e-5)
    times={}
    for updates in (32,64,128):
        net.clear();net.updates=updates;net.predict(last,x,y,actor)
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(50):p,inf=net.predict(last,x,y,actor,details=True)
        torch.cuda.synchronize();times[updates]=dict(ms_per_batch=1000*(time.perf_counter()-start)/50,gap_mean=float(inf['gap'].mean()),gap_max=float(inf['gap'].max()))
    result=dict(passed=True,zero_sum_max=float(zero.abs().max()),equal_expert_max=equal_error,timings=times)
    atomic(OUT/'bayesian_checks.json',result);event(stage='bayesian_checks_passed',**result)
    del net,e;clean()


def fit_probe():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1).detach();checks(d,t,original)
    data=dataset(d,OUT/'broader_data/rows.pt');data.pop('expanded')
    result={};folder=OUT/'bayesian';folder.mkdir(exist_ok=True)
    for name,capacity in [('capacity',True),('generalization',False)]:
        torch.manual_seed(261126);net=BayesianLeaf(d,t,base,updates=64)
        opt=torch.optim.Adam(net.parameters(),lr=.003 if capacity else .0003)
        ds=data['range_panel'];steps=1500 if capacity else 3000;curve=[];best=None;start=time.perf_counter()
        for step in range(steps+1):
            if step in (0,250,750,1500,3000):
                with torch.no_grad():
                    if capacity:
                        ix=torch.arange(len(ds.rows),device=d.device);metrics={'all':ds.metrics(net,ix)}
                    else:metrics={k:v.metrics(net,v.valid) for k,v in data.items()}
                selection=sum(v['weighted_rmse'] for k,v in metrics.items() if k!='fresh')/(1 if capacity else 2)
                row=dict(step=step,metrics=metrics,selection=selection,seconds=time.perf_counter()-start)
                curve.append(row);event(stage='bayesian_fit',arm=name,target=steps,**row)
                if best is None or selection<best['selection']:
                    best=row
                    if not capacity:torch.save(dict(kind=net.kind,state={k:v.cpu() for k,v in net.state_dict().items()},updates=64,step=step),folder/'model.pt')
                result[name]=dict(best=best,curves=curve);atomic(OUT/'bayesian_fit.json',result)
            if step==steps:break
            parts=[]
            for group in ([ds] if capacity else list(data.values())):
                pool=torch.arange(len(group.rows),device=d.device) if capacity else group.train
                ix=pool[torch.randint(len(pool),(96 if capacity else 32,),device=d.device)]
                parts.append([getattr(group,k)[ix] for k in ('last','x','y','actor','target','weights')])
            last,x,y,actor,target,w=[torch.cat(v) for v in zip(*parts)]
            pred=net.predict(last,x,y,actor)
            loss=((pred-target).square()*w).sum(1).mean()
            if not capacity:loss=loss+.001*(net.experts-base[:,None]).square().mean()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():net.experts.clamp_(-1,1)
        net.clear();del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Two-sided leaf diagnostic complete; no whole-game policy built.'))
    event(stage='bayesian_study_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'bayesian_launch.json');assert not(old and same(old))
        assert read(OUT/'queue.json').get('stage')=='complete'
        with (OUT/'bayesian.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_bayesian_leaf'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'bayesian_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            atomic(OUT/'queue.json',dict(stage='bayesian_probe',note='Tiny two-sided continuation game: correctness, speed, capacity, then held-out fitting.'))
            fit_probe()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
