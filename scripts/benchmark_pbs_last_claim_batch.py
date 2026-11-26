"""Finite GPU timings of independent compact PBS solves; no belief pooling."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/range_leaf_20261123'


def event(**v):
    from scripts.run_pbs_sog import atomic
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    OUT.mkdir(parents=True,exist_ok=True);atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def bank():
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_learning_lab import model
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
    from scripts.run_pbs_sog import save
    d,t,c=setup()
    state=torch.load(OUT.parent/'matrix_fit_review_20261122/projected_payoff.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    with torch.no_grad():
        x=d.new_full((1,len(d)),1/len(d))
        s=FastExplicitChoiceSearch(d,t,net,updates=16,extra_edges=0,passes=0)
        q=s.solve(0,x,x);ids=q.e.tree.boundary
        xx,yy=(v[0,ids].cpu() for v in q.reach)
        save(OUT/'frontier_bank.pt',dict(x=xx,y=yy,states=(q.e.tree.lasts[ids]+1).cpu(),
            actor=q.e.tree.actor,source='16-update projected full-two-ply opening, pre-choice frontier reach'))
    event(stage='bank_saved',frontiers=len(ids),opening_seconds=q.metrics['seconds'])


def probe(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_last_claim_batched import BatchedRangeGames,BatchedRangeLearner
    from scripts.run_pbs_sog import atomic,save
    d,t,c=setup();data=torch.load(OUT/'frontier_bank.pt',weights_only=False)
    initial=torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt',map_location=d.device,weights_only=False)['policy']
    initial=initial[None].expand(2,-1,-1,-1).contiguous()
    eligible=torch.where((data['states']>=a.start)&(data['states']<min(a.start+8,t.shape[-1]+1)))[0]
    ids=eligible[torch.linspace(0,len(eligible)-1,a.batch).long()]
    states=data['states'][ids].to(d.device);actors=torch.full_like(states,data['actor'])
    game=BatchedRangeGames(d,t,a.batch,start_state=a.start,initial_policy=initial)
    game.configure(states,actors,data['x'][ids].to(d.device),data['y'][ids].to(d.device))
    learner=BatchedRangeLearner(game)
    with torch.no_grad():
        tic=time.perf_counter();learner.compile();torch.cuda.synchronize();compile_s=time.perf_counter()-tic
        curve=[];elapsed=0.;previous=0;matrices={}
        budgets=(32,64,128,256,2048) if a.quality else (32,64,128)
        for n in budgets:
            tic=time.perf_counter();learner.advance(n-previous);torch.cuda.synchronize()
            elapsed+=time.perf_counter()-tic;previous=n
            row=dict(updates=n,seconds=elapsed,seconds_per_PBS=elapsed/a.batch)
            if a.quality:
                p=learner.average();v=game.evaluate(p);grad,mass,reach=game.derivatives(p,v)
                gain=(grad.masked_fill(~game.legal[None,None,:,None],-torch.inf).amax(-1)-(grad*p).sum(-1)).sum(-1)
                row.update(one_node_gain_win_pp=(50*gain.amax(-1).mean(0)).tolist(),
                    terminal_probability_error=float(((mass[:,:,1:]*p[:,:,1:,:,0]).sum((1,2,3))-1).abs().max()),
                    normalization_error=float((p.sum(-1)-1).abs().max()))
                matrices[n]=v[game.ids,game.actors,game.states].cpu()
            curve.append(row)
        result=dict(batch=a.batch,start_state=a.start,compile_seconds=compile_s,curve=curve,
                    peak_gib=torch.cuda.max_memory_allocated()/2**30,independent_beliefs=True)
        if a.quality:
            reference=matrices[2048];weights=game.joint.cpu()
            for row in curve:
                error=matrices[row['updates']]-reference
                row['weighted_pair_RMSE_vs2048']=float((error.square()*weights).sum((1,2)).mean().sqrt())
            save(OUT/f'quality_s{a.start}.pt',dict(matrices=matrices,joint=weights,states=states.cpu()))
        atomic(OUT/f'batch_{a.batch}_s{a.start}{"_quality" if a.quality else ""}.json',result)
        event(stage='batch_probe',**result)


def sweep():
    command=[sys.executable,'-u',__file__]
    if not (OUT/'frontier_bank.pt').exists():subprocess.run(command+['bank'],check=True)
    for start in (8,48):
        for batch in (1,4,16,32,64):
            name=f'batch_{batch}_s{start}'
            if (OUT/f'{name}.json').exists():continue
            event(stage='batch_timing',batch=batch,start_state=start)
            with (OUT/f'{name}.log').open('a') as f:
                try:r=subprocess.run(command+['probe','--batch',str(batch),'--start',str(start)],stdout=f,stderr=f,timeout=180)
                except subprocess.TimeoutExpired:
                    event(stage='batch_rejected',batch=batch,start_state=start,reason='180-second time cap');break
            if r.returncode:
                tail=(OUT/f'{name}.log').read_text()[-3000:]
                if 'out of memory' in tail.lower():
                    event(stage='batch_rejected',batch=batch,start_state=start,reason='CUDA memory limit');break
                raise RuntimeError(tail)
    for start in (8,48):
        with (OUT/f'quality_s{start}.log').open('a') as f:
            subprocess.run(command+['probe','--batch','4','--start',str(start),'--quality'],stdout=f,stderr=f,check=True,timeout=180)
    event(stage='timing_complete',description='Independent range games measured; policy integration follows.')


def cheap(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_range_continuation import BackwardWorkspace
    from scripts.run_pbs_sog import atomic
    d,t,c=setup();data=torch.load(OUT/'frontier_bank.pt',weights_only=False)
    p=torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt',map_location=d.device,weights_only=False)['policy']
    ref=p[None].expand(2,-1,-1,-1).contiguous()
    ids=torch.where((data['states']>=a.start)&(data['states']<min(a.start+8,t.shape[-1]+1)))[0]
    ids=ids[torch.linspace(0,len(ids)-1,a.batch).long()]
    states=data['states'][ids].to(d.device);xx=data['x'][ids].to(d.device);yy=data['y'][ids].to(d.device)
    with torch.no_grad():
        began=time.perf_counter();w=BackwardWorkspace(d,t,ref,a.batch,a.start)
        torch.cuda.synchronize();build=time.perf_counter()-began
        w.run(states,0,xx,yy);torch.cuda.synchronize();began=time.perf_counter()
        for _ in range(10):value=w.run(states,0,xx,yy)
        torch.cuda.synchronize();elapsed=(time.perf_counter()-began)/10
        # Captured and uncaptured arithmetic must produce the same policies'
        # terminal payoffs, including for the opposite starting actor.
        captured=value.clone();w.step()
        torch.testing.assert_close(w.output,captured,rtol=2e-5,atol=2e-6)
        for actor in (0,1):
            captured=w.run(states,actor,xx,yy).clone();w.step()
            torch.testing.assert_close(w.output,captured,rtol=2e-5,atol=2e-6)
        result=dict(batch=a.batch,start_state=a.start,compile_seconds=build,seconds=elapsed,
                    seconds_per_PBS=elapsed/a.batch,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                    max_abs_payoff=float(value.abs().max()),cuda_graph_parity=True)
        atomic(OUT/f'cheap_b{a.batch}_s{a.start}.json',result);event(stage='cheap_probe',**result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['bank','probe','sweep','cheap']);p.add_argument('--batch',type=int,default=4)
    p.add_argument('--start',type=int,default=8);p.add_argument('--quality',action='store_true');p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'timing_queue.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));sys.exit(0)
    try:
        if a.mode=='bank':bank()
        elif a.mode=='probe':probe(a)
        elif a.mode=='cheap':cheap(a)
        else:sweep()
    except Exception:event(stage='failed',error=traceback.format_exc());raise
