"""Finite validation, timing, and frozen CALL/M block-policy matches."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_blocks_20261123'
SOURCE=LAB/'matrix_fit_review_20261122/projected_payoff.pt'


def event(**kw):
    row=dict(utc=utc(),**kw);atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def save(path,value):
    import torch
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    torch.save(value,temp);temp.replace(path)


def setup(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import setup as base
    from scripts.pbs_sog_learning_lab import model
    from scripts.pbs_matrix_blocks import MatrixBlockSearch
    d,t,c=base();state=torch.load(SOURCE,map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']).requires_grad_(False);net.prepare()
    search=MatrixBlockSearch(d,t,net,updates=a.updates,leaf_chunk=a.chunk,log=event)
    return d,t,net,search


def bench(a):
    import torch
    from scripts.benchmark_pbs_block_d1 import rows
    from scripts.pbs_matrix_blocks import MatrixBlockTree,MatrixBlockEngine
    d,t,net,search=setup(a);results=[]
    cases=[(8,1,chunk) for chunk in (1024,4096,8192,16384)]
    # Tune upwards as well as checking the single-game latency.
    cases += [(last,batch,a.chunk) for last in (8,35,55,62) for batch in (1,4,16,64)]
    if a.full:cases=[(-1,1,chunk) for chunk in (4096,16384)]
    for last,batch,chunk in cases:
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        if last<0:x=d.new_full((1,len(d)),1/len(d));y=x.clone()
        else:
            _,x,y=rows(last,batch,d.device)
            # Preserve the requested claim; rows are timing-only saved PBS mixtures.
        start=time.perf_counter();tr=MatrixBlockTree(t.shape[-1],last,0,d.device,search.depth(last))
        e=MatrixBlockEngine(tr,d,t,len(x),net=net,graph=last>=0,leaf_chunk=chunk)
        built=time.perf_counter()-start;event(stage='benchmark',last=last,batch=len(x),chunk=chunk,edges=tr.e)
        e.stream(x,y,a.bench_updates,{},lambda *args:None,log=event)
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        row=dict(last=last,depth=tr.depth,batch=len(x),chunk=chunk,edges=tr.e,updates=a.bench_updates,
            setup_seconds=built,total_seconds=elapsed,compile_seconds=e.graph_seconds,
            seconds_per_pbs=elapsed/len(x),peak_gib=torch.cuda.max_memory_allocated()/2**30)
        # Additional updates amortize graph setup and expose the actual kernel rate.
        begin=time.perf_counter();e.advance(a.bench_updates);torch.cuda.synchronize()
        row['steady_seconds']=time.perf_counter()-begin
        row['pbs_updates_per_second']=len(x)*a.bench_updates/row['steady_seconds']
        assert all(torch.isfinite(z).all() for z in (*e.reg,e.choice_reg))
        results.append(row);atomic(OUT/('opening_timing.json' if a.full else 'timings.json'),results)
        event(stage='benchmark_complete',**row);e.close();del e,tr;gc.collect();torch.cuda.empty_cache()
    return results


def scores(values):
    import numpy as np
    z=np.asarray(values,dtype=float);n=len(z)
    if not n:return None
    mean=float(z.mean());half=1.96*float(z.std(ddof=1))/math.sqrt(n) if n>1 else None
    return dict(n=n,win_percent=100*mean,ci95=None if half is None else [100*(mean-half),100*(mean+half)])


def prefix_values(records,seat):
    by_index={r['index']:r['controlled'] for r in records if r['seat']==seat}
    n=0
    while n in by_index:n+=1
    return [by_index[i] for i in range(n)]


def score(a):
    import numpy as np
    import torch
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_gsg_eval import initial_state,linear_draw,FixedOpponent,play_block
    from scripts.pbs_matrix_blocks import MatrixBlockRows
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    d,t,net,search=setup(a)
    tag='block_M_H152' if a.updates==4096 else f'smoke_block_M_{a.updates}'
    out=OUT/tag;out.mkdir(exist_ok=True)
    config=dict(source=str(SOURCE.relative_to(ROOT)),digest=hashlib.sha256(net.call_payoff.cpu().numpy().tobytes()).hexdigest(),
        updates=a.updates,depth='A011: opening4; later2/3/4',gadget=False,private_iterates='linear per block',
        seed=a.seed,games=a.games,opponent='H152',controls='256 hybrid rollouts, coefficient1',chunk=a.chunk,
        batch=a.batch,engine_digest=hashlib.sha256((ROOT/'scripts/pbs_matrix_blocks.py').read_bytes()).hexdigest())
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:atomic(out/'config.json',config)
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    opponent=FixedOpponent(hybrid=hybrid)
    controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed,inference_rows=16384)
    jobs=[(seat,i) for i in range(a.games) for seat in (0,1)]
    states={};draws={}
    for seat,i in jobs:
        path=out/'states'/f'{seat}_{i:05d}.pt'
        if path.exists():states[seat,i]=torch.load(path,map_location='cpu',weights_only=False)
        else:
            seed=a.seed+seat*1000003+i*1009
            state=initial_state(d,seat,seed,search.budget(-1));states[seat,i]=state
            draws.setdefault(state['opening_draw'],[]).append((seat,i))
    if draws:
        uniform=d.new_full((1,len(d)),1/len(d))
        e,x,y,mapping,metrics=search.prepare(-1,0,uniform,uniform)
        atomic(out/'opening_topology.json',metrics)
        resume=torch.load(out/'opening_checkpoint.pt',map_location='cpu',weights_only=False) if (out/'opening_checkpoint.pt').exists() else None
        # Checkpoint includes every already-consumed trajectory state. Never
        # silently resample or restart an opening after an interrupted solve.
        if resume is not None:
            assert all(it>int(resume['counter']) for it in draws),'Missing opening state before checkpoint'
        def consume(it,items,p,b):
            rows=MatrixBlockRows(e.tree,p,b)
            for seat,i in items:
                controls.generator.manual_seed(a.seed+seat*1000003+i*1009+70000000)
                state=play_block(d,t,rows,opponent,states[seat,i],controls)
                states[seat,i]=state;save(out/'states'/f'{seat}_{i:05d}.pt',state)
            event(stage='opening_samples',candidate=tag,update=it,updates=a.updates,
                sampled=len(list((out/'states').glob('*.pt'))),
                requested=2*a.games)
        began=time.perf_counter()
        e.stream(x,y,search.budget(-1),draws,consume,raw_beliefs=True,resume=resume,
            checkpoint=lambda state:save(out/'opening_checkpoint.pt',state),checkpoint_every=512,
            log=lambda **kw:event(stage='opening',candidate=tag,**kw))
        atomic(out/'opening_result.json',dict(**metrics,seconds=time.perf_counter()-began,
            peak_gib=torch.cuda.max_memory_allocated()/2**30))
        e.close();del e,resume;gc.collect();torch.cuda.empty_cache()
    completed=[]
    if (out/'matches.jsonl').exists():completed=[json.loads(line) for line in (out/'matches.jsonl').read_text().splitlines() if line.strip()]
    done={(r['seat'],r['index']) for r in completed}
    while len(done)<len(jobs):
        groups={}
        for seat,i in jobs:
            if (seat,i) in done:continue
            state=states[seat,i]
            if not state['done']:
                history=state['history'];key=(history.bit_length()-1,history.bit_count()%2)
                groups.setdefault(key,[]).append((seat,i));continue
            controlled=state['score']+state['controls'][0]
            row=dict(seat=seat,index=i,seed=a.seed,opponent='H152',raw=state['score'],controlled=controlled,
                controls=state['controls'],actions=state['actions'],blocks=state['blocks'],seconds=state.get('later_seconds',0.))
            with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            completed.append(row);done.add((seat,i))
            ss={f'P{s+1}':scores(prefix_values(completed,s)) for s in (0,1)}
            if ss[f'P{seat+1}']:
                event(stage='evaluation',candidate=tag,opponent='H152',seat=seat,completed=ss[f'P{seat+1}']['n'],requested=a.games,score=ss[f'P{seat+1}'])
        if not groups:break
        # Only topology is shared: every game retains its own ranges, private
        # iteration draw, true scoring joint, and control-variate random stream.
        last,actor=max(groups,key=lambda key:len(groups[key]));items=groups[last,actor][:a.batch]
        xx,yy=(torch.cat([states[key][name] for key in items]).to(d.device) for name in ('x','y'))
        requests={}
        for j,key in enumerate(items):
            state=states[key];rng=np.random.default_rng();rng.bit_generator.state=state['rng']
            draw=linear_draw(rng,search.budget(last));state['rng']=rng.bit_generator.state
            requests.setdefault(draw,[]).append((j,key))
        began=time.perf_counter();e,xx,yy,mapping,metrics=search.prepare(last,actor,xx,yy)
        def consume(it,chosen,p,b):
            for j,key in chosen:
                state=states[key]
                controls.generator.set_state(state['control_rng'])
                rows=MatrixBlockRows(e.tree,tuple(v[j:j+1] for v in p),tuple(v[j:j+1] for v in b))
                state=play_block(d,t,rows,opponent,state,controls)
                state['later_seconds']=state.get('later_seconds',0.)+(time.perf_counter()-began)/len(items)
                state['block_metrics'].append(dict(draw=it,budget=search.budget(last),**metrics))
                states[key]=state;seat,i=key;save(out/'states'/f'{seat}_{i:05d}.pt',state)
        e.stream(xx,yy,max(requests),requests,consume,raw_beliefs=True,
            log=lambda **kw:event(stage='later_blocks',candidate=tag,batch=len(items),finished=len(done),total=len(jobs),**kw))
        e.close();del e;gc.collect();torch.cuda.empty_cache()
    ss={f'P{s+1}':scores([r['controlled'] for r in completed if r['seat']==s]) for s in (0,1)}
    combined=(ss['P1']['win_percent']+ss['P2']['win_percent'])/2
    radius=math.hypot(*[(s['ci95'][1]-s['ci95'][0])/2 for s in ss.values()])/2
    result=dict(scores=ss,combined_win_percent=combined,combined_ci95=[combined-radius,combined+radius],
        opponent='H152',metric='fixed_opponent_win_rate_not_D1_gap',config=config)
    atomic(out/'result.json',result);event(stage='complete',candidate=tag,**result)


def main(a):
    import torch
    OUT.mkdir(parents=True,exist_ok=True)
    paused=None
    if a.pause_learner:
        owner=json.loads((OUT/'ownership.json').read_text());worker=owner['learner']
        if same(worker):
            assert identity(worker['pid'])['state'] not in ('T','t')
            os.kill(worker['pid'],signal.SIGSTOP);paused=worker
            time.sleep(.5);event(stage='temporary_pause',learner=worker['pid'])
    atomic(OUT/'worker.json',dict(pid=os.getpid(),utc=utc(),args=vars(a)))
    try:
        assert torch.cuda.is_available(),'CUDA required; never run this on CPU'
        with torch.no_grad():
            if a.mode=='bench':bench(a)
            elif a.mode=='score':score(a)
            elif a.mode=='gates':
                child=subprocess.run([sys.executable,'-m','pytest','tests/test_pbs_matrix_blocks.py','-q','--disable-warnings'],cwd=ROOT)
                if child.returncode:raise RuntimeError('Matrix block validation failed')
                atomic(OUT/'gates.json',dict(passed=True,utc=utc()))
    except BaseException:
        event(stage='failed',error=traceback.format_exc());raise
    finally:
        if paused and same(paused):os.kill(paused['pid'],signal.SIGCONT)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['gates','bench','score'],required=True)
    p.add_argument('--updates',type=int,default=4096);p.add_argument('--games',type=int,default=256);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--chunk',type=int,default=8192);p.add_argument('--bench-updates',type=int,default=32)
    p.add_argument('--seed',type=int,default=2026112320);p.add_argument('--pause-learner',action='store_true');p.add_argument('--full',action='store_true')
    main(p.parse_args())
