"""Bounded, restart-free profiling of the iterative continuation evaluator.

The supervisor temporarily suspends the existing scorer in memory, runs the
probe with a timeout, and resumes the same process in finally. It never
touches the original paused learner or the study's ownership files.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from scripts.control_pbs_range_iterative import OUT, atomic, identity, same, utc


def emit(**row):
    row['utc'] = utc()
    print(json.dumps(row), flush=True)


def inspect():
    import torch
    bank = torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt', map_location='cpu', weights_only=False)
    x, y, states = bank['x'], bank['y'], bank['states']
    x = x/x.amax(-1, keepdim=True).clamp_min(torch.finfo(x.dtype).tiny)
    y = y/y.amax(-1, keepdim=True).clamp_min(torch.finfo(y.dtype).tiny)
    keys = torch.cat((states[:, None], x, y), -1)
    union = ((x > 0) | (y > 0)).sum(-1).float()
    support = {}
    for key, value in [('P1', (x>0).sum(-1).float()), ('P2', (y>0).sum(-1).float()), ('union', union)]:
        support[key] = dict(mean=float(value.mean()), quantiles=torch.quantile(value, torch.tensor([0., .25, .5, .75, 1.])).tolist())
    saved = OUT/'range_iter128_4k/matches.jsonl'
    matches = [json.loads(s) for s in saved.read_text().splitlines()] if saved.exists() else []
    events = [json.loads(s) for s in (OUT/'events.jsonl').read_text().splitlines()]
    complete = [r for r in events if r.get('stage')=='range_policy_search' and r.get('update')==r.get('updates')]
    matrices = [r for r in events if r.get('stage')=='range_continuations' and r.get('completed')==r.get('requested')]
    result = dict(bank_rows=len(x), exact_normalized_unique_rows=len(torch.unique(keys, dim=0)), support=support,
                  scored={str(s):sum(r['seat']==s for r in matches) for s in (0, 1)},
                  scored_seconds=sum(r['seconds'] for r in matches), scored_resolver_seconds=sum(r['resolver_seconds'] for r in matches),
                  new_anchor_solves=sum(r['new_solves'] for r in matches), completed_resolves=len(complete),
                  matrix_seconds=sum(r['seconds'] for r in matrices), matrix_count=sum(r['completed'] for r in matrices),
                  last_resolves=complete[-5:])
    atomic(OUT/'speed_audit_live.json', result)
    emit(stage='live_audit', **result)


def bench():
    import gc
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_iterative_continuation import IterativeWorkspace
    d, t, _ = setup()
    bank = torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt', map_location=d.device, weights_only=False)
    prior = torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt', map_location=d.device, weights_only=False)['policy']
    ref = prior[None].expand(2, -1, -1, -1).contiguous()
    results = []

    def timer(fn, n=8):
        fn(); torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(n): fn()
        end.record(); end.synchronize()
        return begin.elapsed_time(end)/1000/n

    with torch.no_grad():
        for start, actual in [(1, 12), (16, 24), (32, 43), (48, 57)]:
            ids = torch.where(bank['states']==actual)[0]
            ids = ids[torch.linspace(0, len(ids)-1, 4, device=d.device).long()]
            states, x, y = bank['states'][ids], bank['x'][ids], bank['y'][ids]
            w = IterativeWorkspace(d, t, ref, 4, start, updates=128)
            baseline = w.run(states, 0, x, y).clone(); torch.cuda.synchronize()
            p = w.learner.p
            v = w.game.evaluate(p); reach = w.game.occupancy(p)
            from scripts.pbs_last_claim_fast import dense_derivatives
            components = {}
            for name, fn in [('backward_values', lambda:w.game.evaluate(p)), ('forward_occupancy', lambda:w.game.occupancy(p)),
                             ('gradients', lambda:dense_derivatives(w.game, p, v, reach)), ('full_step', lambda:w.learner.step())]:
                fn(); torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph): fn()
                components[name] = timer(graph.replay, 16)
                del graph
            original = timer(lambda:w.run(states, 0, x, y), 3)
            # Same operators and order, just capture eight steps in one graph.
            w.begin(); torch.cuda.synchronize()
            block = torch.cuda.CUDAGraph()
            with torch.cuda.graph(block):
                for _ in range(8):w.learner.step()
            def block_run():
                w.begin_graph.replay()
                for _ in range(16):block.replay()
                w.end_graph.replay()
                return w.output
            chunked = timer(block_run, 3)
            after = block_run().clone(); torch.cuda.synchronize()
            exact_block = torch.equal(after, baseline)
            row = dict(start=start, actual_state=actual, batch=4, original_seconds=original,
                       chunk8_seconds=chunked, chunk8_bit_exact=exact_block,
                       chunk8_max_error=float((after-baseline).abs().max()), components_seconds=components)
            del block, w, p, v, reach
            gc.collect(); torch.cuda.empty_cache()
            fine = IterativeWorkspace(d, t, ref, 4, actual, updates=128)
            fine_value = fine.run(states, 0, x, y).clone(); torch.cuda.synchronize()
            fine_time = timer(lambda:fine.run(states, 0, x, y), 3)
            joint = fine.game.joint
            row.update(exact_suffix_seconds=fine_time, exact_suffix_max_error=float((fine_value-baseline).abs().max()),
                       exact_suffix_weighted_rmse=float(((fine_value-baseline).square()*joint).sum((1,2)).mean().sqrt()))
            results.append(row); emit(stage='timed', **row)
            atomic(OUT/'speed_audit_benchmark.json', dict(utc=utc(),results=results))
            del fine, fine_value, baseline, after, joint
            gc.collect(); torch.cuda.empty_cache()


def kernel_bench():
    import gc
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    from scripts.pbs_sog_iterative_continuation import IterativeWorkspace
    from scripts.pbs_last_claim_fast import FastRangeGames, kernels
    d,t,_=setup()
    bank=torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt',map_location=d.device,weights_only=False)
    prior=torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt',map_location=d.device,weights_only=False)['policy']
    ref=prior[None].expand(2,-1,-1,-1).contiguous()
    original_args=FastRangeGames._args
    warp_setting=[4]
    def tuning_args(self):
        return dict(**original_args(self),num_warps=warp_setting[0])
    FastRangeGames._args=tuning_args
    rows=[]
    with torch.no_grad():
        for start,actual in [(1,12),(16,24),(32,43),(48,57)]:
            ids=torch.where(bank['states']==actual)[0]
            ids=ids[torch.linspace(0,len(ids)-1,4,device=d.device).long()]
            states,x,y=bank['states'][ids],bank['x'][ids],bank['y'][ids]
            reference=None
            for warps in (4,8,16,2,1):
                warp_setting[0]=warps
                w=IterativeWorkspace(d,t,ref,4,start,updates=128)
                value=w.run(states,0,x,y).clone();torch.cuda.synchronize()
                if reference is None:reference=value.clone()
                tic=time.perf_counter()
                for _ in range(2):w.run(states,0,x,y)
                torch.cuda.synchronize();seconds=(time.perf_counter()-tic)/2
                p=w.game.uniform();v=torch.zeros_like(w.game.occupancy(p))
                compiled=kernels()[0][(4,(w.game.h*w.game.h+31)//32)](p,w.game.call,v,**w.game._args())
                row=dict(start=start,actual_state=actual,warps=warps,seconds=seconds,bit_exact=torch.equal(value,reference),
                         max_error=float((value-reference).abs().max()),
                         weighted_rmse=float(((value-reference).square()*w.game.joint).sum((1,2)).mean().sqrt()),
                         registers=compiled.n_regs,spills=compiled.n_spills)
                rows.append(row);emit(stage='kernel_timed',**row)
                atomic(OUT/'speed_audit_kernels.json',dict(utc=utc(),results=rows))
                del w,value,p,v;gc.collect();torch.cuda.empty_cache()


def prefix_bench():
    import gc
    import torch
    from scripts.benchmark_pbs_block_d1 import setup
    import scripts.pbs_sog_iterative_continuation as module
    from scripts.pbs_last_claim_fast import FastRangeGames
    from scripts.pbs_last_claim_live_suffix import LiveSuffixRangeGames
    d,t,_=setup()
    bank=torch.load(OUT.parent/'range_leaf_20261123/frontier_bank.pt',map_location=d.device,weights_only=False)
    prior=torch.load(ROOT/'artifacts/pbs55_baselines_20261110/backward_baseline.pt',map_location=d.device,weights_only=False)['policy']
    ref=prior[None].expand(2,-1,-1,-1).contiguous();rows=[]
    with torch.no_grad():
        for start,actual in [(1,12),(16,24),(32,43),(48,57),(64,68)]:
            for mixed in (False,True):
                if mixed:ids=torch.where((bank['states']>=max(2,start))&(bank['states']<min(70,start+16)))[0]
                else:ids=torch.where(bank['states']==actual)[0]
                ids=ids[torch.linspace(0,len(ids)-1,4,device=d.device).long()]
                states,x,y=bank['states'][ids],bank['x'][ids],bank['y'][ids]
                reference={};row=dict(start=start,actual_states=states.tolist(),mixed=mixed)
                for implementation,cls in [('original',FastRangeGames),('live_prefix',LiveSuffixRangeGames)]:
                    module.FastRangeGames=cls
                    w=module.IterativeWorkspace(d,t,ref,4,start,updates=128)
                    timings=[]
                    for actor in (0,1):
                        value=w.run(states,actor,x,y).clone();torch.cuda.synchronize()
                        tic=time.perf_counter()
                        for _ in range(2):w.run(states,actor,x,y)
                        torch.cuda.synchronize();seconds=(time.perf_counter()-tic)/2;timings.append(seconds)
                        if implementation=='original':reference[actor]=value
                        else:
                            row[f'actor{actor}_bit_exact']=torch.equal(reference[actor],value)
                            row[f'actor{actor}_max_error']=float((reference[actor]-value).abs().max())
                    row[implementation+'_seconds']=sum(timings)/len(timings)
                    del w,value;gc.collect();torch.cuda.empty_cache()
                row['speedup']=row['original_seconds']/row['live_prefix_seconds']
                rows.append(row);emit(stage='prefix_timed',**row)
                atomic(OUT/'speed_audit_prefix.json',dict(utc=utc(),results=rows))


def supervised(pid, experiment):
    worker = identity(pid)
    assert 'scripts/run_pbs_range_leaf_study.py' in worker['command'] and worker['state'] not in ('T','t','Z')
    lease = json.loads((OUT/'ownership.json').read_text())
    assert not lease.get('resumed') and lease['deadline'] > time.time()+900
    emit(stage='pausing_existing_scorer_in_memory', worker=worker)
    os.kill(pid, signal.SIGSTOP)
    child = None
    try:
        child = subprocess.Popen([sys.executable, '-u', __file__, experiment], cwd=ROOT)
        code = child.wait(timeout=540)
        if code:raise RuntimeError(f'Benchmark exited {code}')
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        if same(worker):os.kill(pid, signal.SIGCONT)
        emit(stage='resumed_original_scorer', worker_pid=pid)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['inspect','bench','kernels','prefix','supervised']);p.add_argument('--pid',type=int)
    p.add_argument('--experiment',choices=['bench','kernels','prefix'],default='bench')
    a=p.parse_args()
    if a.mode=='inspect':inspect()
    elif a.mode=='bench':bench()
    elif a.mode=='kernels':kernel_bench()
    elif a.mode=='prefix':prefix_bench()
    else:supervised(a.pid,a.experiment)
