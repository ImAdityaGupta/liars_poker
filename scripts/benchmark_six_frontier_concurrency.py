"""Bounded same-work benchmark: serial versus two independent later solves.

No policy/cache mutations. Runs only after the final scoring queue releases its
lock. Worker outputs are compared to ensure concurrency changes no solve recipe.
"""
import argparse,gc,json,os,subprocess,sys,time,statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_frontier_20261201'
DEST=OUT/'concurrency_benchmark'

def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)

def worker(name,indices):
    import torch
    from scripts.pbs_checkpoint_policy import players
    from scripts.pbs_six_frontier_study import SOURCE
    from scripts.pbs_regularized_gadget import RegularizedSummary
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    d,t,net,policies=players(SOURCE,progress=None)
    rows=json.loads((DEST/'selection.json').read_text())['rows'];prepared=[]
    for i in indices:
        row=rows[i];p=policies[row['seat']]
        summary=p.opening.summary(int(row['history']),d.device)
        prepared.append((i,p.search,summary))
    u=d.new_full((1,len(d)),1/len(d))
    def solve(item):
        i,search,summary=item;tick=time.perf_counter()
        solution=search.solve(summary.history,u,u,summary=summary)
        torch.cuda.synchronize();elapsed=time.perf_counter()-tick
        tr=solution.e.tree;actor=tr.actor;degree=int(tr.degrees[0]);start=int(tr.offsets[0])
        # Root action distributions, root values, and topology are compared.
        root=solution.p[actor][:,start:start+degree].detach().cpu()
        values=[v[:,0].detach().cpu() for v in solution.values]
        result=dict(index=i,seconds=elapsed,edges=tr.e,nodes=tr.n,
                    root=root,values=values,masks=[int(x) for x in tr.masks])
        del solution;gc.collect();torch.cuda.empty_cache()
        return result
    warm=solve(prepared[0]);del warm
    write(DEST/f'{name}_ready.json',dict(utc=time.time()))
    release=DEST/f'{name.split("_")[0]}_release.json'
    until=time.time()+120
    while not release.exists():
        if time.time()>until:raise TimeoutError('Benchmark barrier expired')
        time.sleep(.1)
    torch.cuda.reset_peak_memory_stats()
    tick=time.perf_counter();results=[solve(item) for item in prepared]
    torch.save(results,DEST/f'{name}.pt')
    write(DEST/f'{name}.json',dict(seconds=time.perf_counter()-tick,
        solve_seconds=[r['seconds'] for r in results],indices=indices,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))

def main():
    import fcntl
    DEST.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if json.loads((OUT/'queue.json').read_text())['stage']!='overnight_research_complete':
            raise RuntimeError('Scoring has not completed')
        # Absolute overnight boundary; benchmark receives at most 10 minutes.
        from scripts.queue_six_frontier_fit import DEADLINE
        if DEADLINE-time.time()<1800:
            write(DEST/'skipped.json',dict(reason='Less than30min remain for benchmarking and backup'));return
        if list(DEST.glob('*_ready.json')) or list(DEST.glob('*_release.json')):
            raise RuntimeError('Use a fresh benchmark destination; stale barriers must not be reused')
        rows=[]
        for seat in (0,1):
            choices=[]
            for p in (OUT/f'plan_cache/six2580/p{seat}').glob('*/complete.json'):
                h=int(p.parent.name)
                if h.bit_count()==5+seat and 20<=h.bit_length()-1<=32:
                    choices.append((h,p))
            for h,p in sorted(choices)[:4]:rows.append(dict(seat=seat,history=str(h)))
        assert len(rows)==8,'Expected eight representative saved handoff anchors'
        write(DEST/'selection.json',dict(rows=rows,criterion='First four sorted anchors per seat at the first handoff; latest claims20–32. No performance-based selection.'))
        stages=[('serial',[list(range(8))]),('parallel',[list(range(0,8,2)),list(range(1,8,2))])]
        timings={}
        for mode,groups in stages:
            children=[];logs=[]
            try:
                for j,indices in enumerate(groups):
                    name=f'{mode}_{j}';log=(DEST/f'{name}.log').open('w');logs.append(log)
                    cmd=[sys.executable,'-m','scripts.benchmark_six_frontier_concurrency','--worker',name,'--indices',*map(str,indices)]
                    children.append(subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True))
                deadline=time.time()+180
                while not all((DEST/f'{mode}_{j}_ready.json').exists() for j in range(len(groups))):
                    if any(p.poll() is not None for p in children):raise RuntimeError('Benchmark worker exited before barrier')
                    if time.time()>deadline:raise TimeoutError('Benchmark initialization exceeded3min')
                    time.sleep(.5)
                tick=time.perf_counter();write(DEST/f'{mode}_release.json',dict(utc=time.time()))
                for p in children:
                    code=p.wait(timeout=max(1,300-(time.perf_counter()-tick)))
                    if code:raise RuntimeError(f'Benchmark worker failed:{code}')
                timings[mode]=time.perf_counter()-tick
            finally:
                for p in children:
                    if p.poll() is None:p.terminate();p.wait(timeout=15)
                for f in logs:f.close()
        import torch
        a={r['index']:r for r in torch.load(DEST/'serial_0.pt',weights_only=False)}
        b={r['index']:r for j in (0,1) for r in torch.load(DEST/f'parallel_{j}.pt',weights_only=False)}
        differences=[]
        for i in a:
            assert a[i]['masks']==b[i]['masks'] and a[i]['edges']==b[i]['edges']
            diff=max(float((a[i]['root']-b[i]['root']).abs().max()),
                *(float((x-y).abs().max()) for x,y in zip(a[i]['values'],b[i]['values'])))
            differences.append(diff)
            assert diff<=2e-5,f'Concurrency changed results:{diff}'
        result=dict(timed_seconds=timings,speedup=timings['serial']/timings['parallel'],
            max_output_difference=max(differences),jobs=8,workers=2,
            note='Same eight cold later solves after per-worker warmup. No caching/publication or evaluation scheduling included. Does not alter any policy, source checkpoint or active production.')
        write(DEST/'result.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--indices',nargs='+',type=int);a=p.parse_args()
    if a.worker:worker(a.worker,a.indices)
    else:
        try:main()
        except Exception:
            import traceback
            write(DEST/'failed.json',dict(traceback=traceback.format_exc()));raise
