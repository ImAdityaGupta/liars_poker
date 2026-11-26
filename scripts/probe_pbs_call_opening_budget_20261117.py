"""Finite CALL-opening convergence probe with guaranteed precision-worker resume.

No evaluation/training policy or live source modules are modified. This child
uses at most 65% of GPU memory; the suspended precision process retains its
state and allocations. A separate watchdog and parent's finally both resume it.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('OMP_NUM_THREADS','2');os.environ.setdefault('MKL_NUM_THREADS','2')
import argparse,gc,json,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

OUT=Path('artifacts/pbs_opening_audit_20261117')

def save(name,value):
    OUT.mkdir(parents=True,exist_ok=True);p=OUT/name;q=p.with_suffix('.tmp')
    q.write_text(json.dumps(value,indent=2));q.replace(p)

def log(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    print(json.dumps(v),flush=True);save('call_probe_status.json',v)

def probe():
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs18_core import Tree
    from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
    from scripts.pbs_opening_call_attack import OpeningCallAttack
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.65)
    d,t,_=game55('cuda');dc,tc=d.cpu(),t.cpu()
    tr=CallTree(d,t,-1,0,4);full=Tree(dc,tc,-1,0,4,shared_calls=True)
    assert torch.equal(tr.parent.cpu(),full.parent[:tr.e])
    assert torch.equal(tr.column.cpu(),full.column[:tr.e])
    engine=LayerCallDepthEngine(tr,1,graph=True)
    root=d.new_full((1,len(d)),1/len(d));started=time.perf_counter()
    with torch.no_grad():
        engine.prepare(root,root);engine.reset(root,root);torch.cuda.synchronize()
        setup=time.perf_counter()-started;rows=[];solving=0.
        for block_end in (128,512,2048,4096):
            first=0 if not rows else rows[-1]['updates']
            tick=time.perf_counter()
            for it in range(first+1,block_end+1):
                engine.average_graph.replay();engine.graph.replay()
            torch.cuda.synchronize();solving+=time.perf_counter()-tick
            # Own realization moments, retaining exactly the deployed linear
            # pre-update iterate mixture. Additional forced rows are unused.
            mean=torch.zeros(full.e,full.h,dtype=torch.float32)
            mean[:tr.e]=engine.sums[0].cpu()/(block_end*(block_end+1)/2)
            scores=[]
            for seat in (0,1):
                attack=OpeningCallAttack(full,mean,seat);r=attack.solve()
                scores.append({k:v for k,v in r.items() if k!='root_attacker_mass_values'})
                del attack;gc.collect()
            row=dict(updates=block_end,scores=scores,solve_seconds=solving,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30)
            rows.append(row);save('call_opening_budget.json',dict(rows=rows,setup_seconds=setup,total_seconds=time.perf_counter()-started))
            log(kind='call_opening_result',**row)
            del mean;gc.collect()
        log(kind='call_opening_complete',seconds=time.perf_counter()-started)

def watchdog(pid,done,seconds=720):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        if Path(done).exists():return
        time.sleep(5)
    try:os.kill(pid,signal.SIGCONT)
    except ProcessLookupError:pass
    log(kind='watchdog_resumed_precision',pid=pid)

def coordinate(half=False,batch=False,single=False):
    pid=json.loads(Path('artifacts/pbs_n006_precision_20261117/worker_pid.json').read_text())['pid']
    cmd=Path(f'/proc/{pid}/cmdline').read_bytes()
    assert b'run_pbs_d1_precision.py' in cmd and b'--run' in cmd
    tag='single_batch' if single else 'batch' if batch else 'half' if half else 'call'
    assert not (OUT/f'{tag}_probe_done').exists(),'Finite probe was already run'
    state=Path(f'/proc/{pid}/stat').read_text().split()[2];assert state not in ('T','Z')
    log(kind='suspending_precision_briefly',pid=pid)
    with (OUT/f'{tag}_probe_watchdog.log').open('a') as f:
        guard=subprocess.Popen([sys.executable,__file__,'--watchdog',str(pid),str(OUT/f'{tag}_probe_done'),str(1320 if half else 720)],
            stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        os.kill(pid,signal.SIGSTOP);time.sleep(5)
        assert Path(f'/proc/{pid}/stat').read_text().split()[2]=='T'
        free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free<23000:raise RuntimeError(f'Insufficient idle GPU memory: {free}MiB')
        log(kind='call_probe_start',free_mib=free)
        with (OUT/f'{tag}_probe_worker.log').open('a') as f:
            command=[sys.executable,'-u','scripts/probe_pbs_response_batching_20261117.py'] if batch else [sys.executable,'-u',__file__,'--half-probe' if half else '--probe']
            if single:command.append('--single-reference')
            result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,timeout=1200 if half else 600)
        if result.returncode:raise RuntimeError(f'{tag} probe failed with exit {result.returncode}')
    finally:
        os.kill(pid,signal.SIGCONT);(OUT/f'{tag}_probe_done').write_text(str(time.time()))
        log(kind='precision_resumed',pid=pid)

def half_probe():
    import torch
    from scripts.pbs55_runtime import game55
    from scripts.pbs_matrix_extension import make_agent
    from scripts.pbs18_core import Tree
    from scripts.pbs_opening_call_attack import OpeningCallAttack
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.75)
    d,t,c=game55('cuda');search=make_agent('HALF0',d,t,c,{}).search
    cpu=Tree(d.cpu(),t.cpu(),-1,0,4,shared_calls=True)
    engine=search._engine(-1,0,1);root=d.new_full((1,len(d)),1/len(d))
    rows=[];started=time.perf_counter()
    def observe(it,p,b):
        if it not in (128,512):return
        mean=(engine.sums[0][0]/(it*(it+1)/2)).cpu()
        scores=[]
        for seat in (0,1):
            attack=OpeningCallAttack(cpu,mean,seat);r=attack.solve()
            scores.append({k:v for k,v in r.items() if k!='root_attacker_mass_values'})
            del attack;gc.collect()
        row=dict(updates=it,scores=scores,elapsed_seconds=time.perf_counter()-started,
                 peak_gib=torch.cuda.max_memory_allocated()/2**30)
        rows.append(row);save('half_opening_budget.json',dict(rows=rows))
        log(kind='half_opening_result',**row)
    with torch.no_grad():
        engine.run(root,root,512,draws=torch.tensor([128,512],device=d.device),observer=observe,values=False,log=log)
    log(kind='half_opening_complete',seconds=time.perf_counter()-started)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--probe',action='store_true');p.add_argument('--half',action='store_true');p.add_argument('--batch',action='store_true');p.add_argument('--single',action='store_true');p.add_argument('--half-probe',action='store_true');p.add_argument('--watchdog',nargs=3)
    a=p.parse_args()
    if a.probe:probe()
    elif a.half_probe:half_probe()
    elif a.watchdog:watchdog(int(a.watchdog[0]),a.watchdog[1],int(a.watchdog[2]))
    else:coordinate(a.half,a.batch or a.single,a.single)
