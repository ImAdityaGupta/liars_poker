"""Finite richer-game test on the existing concentrated range dataset."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,read,atomic,event,clean
from scripts.control_pbs_leaf_study import identity,same
from scripts.probe_pbs_data_density import RangeData,FOLDER
from scripts.pbs_small_continuation_game import SmallContinuationGame
from scripts.pbs_bayesian_leaf import BayesianLeaf


@torch.no_grad()
def check(d,t,base,claim,ds):
    # Exact same two-response game as the existing implementation, just
    # differently packed and shared across PBSs. Check both seat conventions.
    old=BayesianLeaf(d,t,base,updates=128)
    new=SmallContinuationGame(d,t,base[claim],claim,a=1,b=2,updates=128)
    new.experts[0].copy_(old.experts[claim]);ix=ds.valid[:16]
    x,y=ds.x[ix],ds.y[ix];actor=ds.actor[ix];last=ds.last[ix]
    p=old.predict(last,x,y,actor);q,info=new.predict(last,x,y,actor,details=True)
    torch.testing.assert_close(p,q,atol=2e-4,rtol=1e-3)
    swapped=new.predict(last,y,x,1-actor).view(-1,2,len(d)).flip(1).flatten(1)
    torch.testing.assert_close(q,swapped,atol=3e-6,rtol=3e-5)
    w=torch.cat((x*(y@d.T),y*(x@d)),1);zero=(q*w).sum(1)/w.sum(1)
    assert float(zero.abs().max())<3e-6
    result=dict(passed=True,parity_max=float((p-q).abs().max()),zero_sum_max=float(zero.abs().max()))
    old.clear();new.clear();del old,new;clean();return result


def run():
    d,t,c,original=setup();rows=[]
    for path in sorted(FOLDER.glob('rows_*.pt'),key=lambda p:int(p.stem.split('_')[1])):
        rows+=torch.load(path,map_location='cpu',weights_only=False)
    ds=RangeData(d,rows);claim=int(ds.last[0]);assert bool((ds.last==claim).all())
    base=(original.call_utility+original.correction).clamp(-1,1).detach()
    results=dict(checks=check(d,t,base,claim,ds),arms={})
    atomic(OUT/'multiaction_fit.json',results)
    for a,b in [(2,1),(2,2),(4,4)]:
        name=f'actor{a}_opponent{b}';torch.manual_seed(261126)
        gen=torch.Generator(device=d.device).manual_seed(26112691)
        net=SmallContinuationGame(d,t,base[claim],claim,a,b,updates=64)
        opt=torch.optim.Adam(net.parameters(),lr=.0003);curve=[];best=None;start=time.perf_counter()
        for step in range(8001):
            if step in (0,500,2000,4000,8000):
                with torch.no_grad():
                    metrics={k:ds.metrics(net,ix) for k,ix in [('train',ds.train),('valid',ds.valid)]}
                    _,info=net.predict(ds.last[ds.valid],ds.x[ds.valid],ds.y[ds.valid],ds.actor[ds.valid],details=True)
                row=dict(step=step,metrics=metrics,inner_gap_mean=float(info['gap'].mean()),seconds=time.perf_counter()-start);curve.append(row)
                if best is None or metrics['valid']['weighted_rmse']<best['metrics']['valid']['weighted_rmse']:
                    best=row;torch.save(dict(a=a,b=b,claim=claim,experts=net.experts.detach().cpu(),step=step),FOLDER/f'{name}.pt')
                results['arms'][name]=dict(best=best,curves=curve)
                atomic(OUT/'multiaction_fit.json',results)
                event(stage='multiaction_fit',arm=name,step=step,target=8000,valid_rmse=metrics['valid']['weighted_rmse'],inner_gap=row['inner_gap_mean'])
            if step==8000:break
            ix=ds.train[torch.randint(len(ds.train),(64,),generator=gen,device=d.device)]
            pred=net.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
            loss=((pred-ds.target[ix]).square()*ds.weights[ix]).sum(1).mean()+.001*(net.experts-base[claim]).square().mean()
            assert bool(torch.isfinite(loss))
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5);opt.step()
            with torch.no_grad():net.experts.clamp_(-1,1)
        saved=torch.load(FOLDER/f'{name}.pt',map_location=d.device,weights_only=False);net.experts.data.copy_(saved['experts'])
        net.clear();net.updates=256
        with torch.no_grad():
            metrics=ds.metrics(net,ds.valid)
            _,info=net.predict(ds.last[ds.valid],ds.x[ds.valid],ds.y[ds.valid],ds.actor[ds.valid],details=True)
        results['arms'][name]['selected_256_updates']=dict(metrics=metrics,inner_gap_mean=float(info['gap'].mean()),inner_gap_max=float(info['gap'].max()))
        atomic(OUT/'multiaction_fit.json',results);net.clear();del net,opt;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite data-density and richer-game tests complete. No whole-game policy promoted.'))
    event(stage='multiaction_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'multiaction_launch.json');assert not(old and same(old))
        with (OUT/'multiaction.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_multiaction_game'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,
                start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'multiaction_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'density_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='multiaction',note='Small saved-data test: both players get latent continuation choices; no neural gate or new teacher labels.'))
            run()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
