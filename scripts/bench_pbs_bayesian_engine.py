"""Validate and time fused latent-choice leaves against the research reference."""
import argparse
import os
import subprocess
import sys
import traceback
import torch
import time
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.control_pbs_leaf_study import identity,same
from scripts.pbs_bayesian_engine import BayesianEngine
from scripts.pbs_bayesian_leaf import BayesianLeaf
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree


@torch.no_grad()
def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    item=torch.load(OUT/'matched_bayesian/game_aux0_seed261126.pt',map_location=d.device,weights_only=False)
    net=BayesianLeaf(d,t,base);net.load_state_dict(item['state']);net.requires_grad_(False);net.prepare()
    result=[];torch.manual_seed(261126)
    for actor,last,batch in [(0,20,1),(1,30,4),(0,50,16)]:
        tree=LargeTree(t.shape[-1],last,actor,d.device,2,[])
        x=torch.rand(batch,len(d),device=d.device);y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        times={};profiles={}
        for arm in ('original','reference','fused'):
            BayesianEngine.fused_responses=arm=='fused'
            e=(LargeChoiceEngine if arm=='original' else BayesianEngine)(tree,d,t,batch,net=original if arm=='original' else net,graph=True)
            e.compile(x,y);torch.cuda.synchronize();start=time.perf_counter();e.advance(512);torch.cuda.synchronize()
            times[arm]=(time.perf_counter()-start)/512
            p,r,v,br=e.inspect();mass=(y@d.T,x@d)
            profiles[arm]=dict(value=[v[s][:,0].clone()/mass[s].clamp_min(1e-30) for s in (0,1)],p=[z.clone() for z in p],
                br=[br[s][:,0].clone()/mass[s].clamp_min(1e-30) for s in (0,1)])
            e.close();del e,p,r,v,br;clean()
        a,b=profiles['reference'],profiles['fused']
        for key in ('value','br'):
            for va,vb in zip(a[key],b[key]):torch.testing.assert_close(va,vb,atol=3e-5,rtol=3e-4)
        row=dict(actor=actor,last=last,batch=batch,seconds_per_update=times,
            speedup=times['reference']/times['fused'],relative_to_original=times['fused']/times['original'],
            normalized_value_max_error=max(float((va-vb).abs().max()) for va,vb in zip(a['value'],b['value'])),
            policy_rms_difference=max(float((va-vb).square().mean().sqrt()) for va,vb in zip(a['p'],b['p'])))
        result.append(row);atomic(OUT/'bayesian_engine_speed.json',dict(passed=True,results=result));event(stage='bayesian_engine_speed',**row)
        del profiles,tree;clean()
    BayesianEngine.fused_responses=False


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'bayesian_speed_launch.json');assert not(old and same(old))
        with (OUT/'bayesian_speed.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.bench_pbs_bayesian_engine'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'bayesian_speed_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'fresh_decisions_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='bayesian_speed',note='Fused GPU leaf-kernel parity and speed benchmark; no policy change.'))
            run()
            atomic(OUT/'queue.json',dict(stage='complete',note='Finite model, data, decision and fused-kernel diagnostics complete.'))
            event(stage='context_diagnostics_complete')
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
