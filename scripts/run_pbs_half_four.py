"""Finite benchmark then whole-block evaluation. No learning or VM control."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,hashlib,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_four import FourPlyHalfSearch,SingleGraphHalfEngine
from scripts.pbs_half_exact_search import ExactHalfBroadEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_half_four_20261116')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-16_02-43-27_5v5_exact_half_four_ply_blocks.md')
PANEL=Path('artifacts/pbs_call_teacher_20261115/diagnosis/panel.pt')


def note(message):
    with REPORT.open('a',encoding='utf8') as f:f.write('\n### '+time.strftime('%H:%M:%S UTC',time.gmtime())+'\n\n'+message+'\n')


def log(**kw):
    z=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(OUT/'status.json',z)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
    print(json.dumps(z),flush=True)


def setup():
    assert torch.cuda.is_available(),'GPU required; no CPU fallback'
    torch.set_num_threads(1);torch.manual_seed(161643)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');return d,t,HalfCallValue(d,t,c).eval()


def positions(target,n,actor,device):
    q=torch.load(PANEL,map_location='cpu',weights_only=False)
    last=int(q['last'][(q['last']-target).abs().argmin()]);ids=torch.where(q['last']==last)[0]
    ids=ids[torch.arange(n)%len(ids)];x,y=(q[k][ids].to(device) for k in ('x','y'))
    if actor:x,y=y,x
    return last,x,y,dict(source=str(PANEL),indices=ids,mirrored=bool(actor))


@torch.no_grad()
def trial(a):
    d,t,net=setup();last,x,y,provenance=positions(a.last,a.batch,a.actor,d.device)
    started=time.perf_counter();tree=SharedMassTree(d,t,last,a.actor,depth=4,shared_calls=True)
    engine=SingleGraphHalfEngine(tree,net,a.batch,graph=True,refresh=1,stable_numerics=True,chunk=2048)
    engine.prepare_graphs(x,y);torch.cuda.synchronize();setup_seconds=time.perf_counter()-started
    torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
    result=engine.run(x,y,a.updates,values=a.full);torch.cuda.synchronize();seconds=time.perf_counter()-started
    row=dict(last=last,actor=a.actor,batch=a.batch,updates=a.updates,seconds=seconds,
        setup_seconds=setup_seconds,pbs_updates_per_second=a.batch*a.updates/seconds,
        peak_gib=torch.cuda.max_memory_allocated()/2**30,free_gib=torch.cuda.mem_get_info()[0]/2**30,
        boundary_rows=len(tree.boundary),edges=tree.e,complete_values=a.full)
    if a.full:
        torch.save(dict(**provenance,last=last,actor=a.actor,x=x.cpu(),y=y.cpu(),
            v0=result['values'][0].cpu(),v1=result['values'][1].cpu(),updates=a.updates,
            value_kind='final average prefix plus newly optimal half-mixture suffix; truncated game'),
            OUT/f'values_{last}_{a.actor}.pt')
    atomic_json(Path(a.result),row);print(json.dumps(row),flush=True)


@torch.no_grad()
def gate():
    d,t,net=setup();checks=[]
    for actor in (0,1):
        last,x,y,_=positions(49,2,actor,d.device)
        # Sparse support as well as ordinary saved ranges.
        x[1,::3]=0;y[1,1::3]=0;x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        tree=SharedMassTree(d,t,last,actor,depth=4,shared_calls=True)
        draws=torch.tensor([7,23],device=d.device);results=[]
        for cls in (ExactHalfBroadEngine,SingleGraphHalfEngine):
            engine=cls(tree,net,2,graph=True,refresh=1,stable_numerics=True)
            r=engine.run(x,y,32,draws,values=True)
            results.append({k:r[k].clone() for k in ('sampled_policy','belief_policy')})
            results[-1]['values']=tuple(v.clone() for v in r['values'])
            if cls is SingleGraphHalfEngine:assert engine.graphs[True] is engine.graphs[False]
            del engine,r;gc.collect();torch.cuda.empty_cache()
        for key in ('sampled_policy','belief_policy'):
            torch.testing.assert_close(results[0][key],results[1][key],atol=0,rtol=0)
        for s in (0,1):torch.testing.assert_close(results[0]['values'][s],results[1]['values'][s],atol=0,rtol=0)
        checks.append(dict(last=last,actor=actor,exact_policy_and_belief_parity=True,sparse=True));log(kind='gate',check=checks[-1])
    atomic_json(OUT/'gate.json',dict(passed=True,checks=checks))


def child(args,name):
    path=OUT/(name+'.log')
    with path.open('w') as f:
        r=subprocess.run([sys.executable,'-u',__file__,*args],stdout=f,stderr=subprocess.STDOUT)
    return r.returncode,path


def benchmark():
    rows=[];chosen={};begin=time.perf_counter()
    for target in (20,35,49):
        available=[];declines=0;best=0.
        for n in (1,2,4,8,16,32,64,128):
            path=OUT/f'trial_{target}_{n}.json';log(kind='batch_sweep',last=target,batch=n)
            code,logs=child(['--trial','--last',str(target),'--batch',str(n),'--updates','8','--result',str(path)],f'trial_{target}_{n}')
            if code:
                error=logs.read_text()[-5000:]
                if 'out of memory' not in error.lower():raise RuntimeError(error)
                rows.append(dict(last=target,batch=n,oom=True));break
            z=json.loads(path.read_text());rows.append(z);available.append(z)
            rate=z['pbs_updates_per_second'];declines=declines+1 if rate<.85*best else 0;best=max(best,rate)
            atomic_json(OUT/'benchmark.json',dict(rows=rows,selected=chosen,complete=False))
            if z['peak_gib']>25 or declines>=2:break
        # Keep live space for sampled-policy extraction and scoring controls.
        safe=[z for z in available if z['peak_gib']<25] or available[:1]
        winner=max(safe,key=lambda z:z['pbs_updates_per_second']);chosen[f"4:{winner['last']}"]=winner['batch']
        atomic_json(OUT/'benchmark.json',dict(rows=rows,selected=chosen,complete=False))
    full=[]
    for target,actor in ((20,0),(35,1),(49,0)):
        path=OUT/f'full_{target}_{actor}.json';log(kind='full_solve',last=target,actor=actor,updates=512)
        code,logs=child(['--trial','--last',str(target),'--actor',str(actor),'--batch','1','--updates','512','--full','--result',str(path)],f'full_{target}_{actor}')
        if code:raise RuntimeError(logs.read_text()[-5000:])
        full.append(json.loads(path.read_text()))
    result=dict(rows=rows,selected=chosen,full=full,seconds=time.perf_counter()-begin,complete=True)
    atomic_json(OUT/'benchmark.json',result)
    lines=['Single CUDA graph matches the previous two-graph sampled policies, belief policies and values **bit for bit**, in both seats, including sparse ranges.',
        '', '| Latest claim (1-based) | Batch cap |','|---|---:|']
    lines += [f"| {int(k.split(':')[1])+1} | {v} |" for k,v in chosen.items()]
    lines+=['','Full 512-update solves, one PBS each, including final value extraction:',
        '', '| Latest claim | Actor | Setup seconds | Solve seconds |','|---|---:|---:|---:|']
    lines += [f"| {z['last']+1} | P{z['actor']+1} | {z['setup_seconds']:.2f} | {z['seconds']:.2f} |" for z in full]
    lines+=['','Batch sizes are caps: the evaluator uses the actual number of waiting PBSs, with no padding. Saved benchmark values describe truncated games; no learning is launched.']
    note('\n'.join(lines));return result


@torch.no_grad()
def evaluate():
    d,t,net=setup();bench=json.loads((OUT/'benchmark.json').read_text())
    search=FourPlyHalfSearch(d,t,net,refresh=1,batches=(8,16,64),adaptive=True,
        opening_updates=512,deep_updates=512,batch_tuning=bench['selected'])
    search.progress_log=log
    op=Opponent55(path='artifacts/reference_hybrid152k/average_policy');op.tag='hybrid152k'
    seed=16164327;controls=HybridRolloutControls(op,t,counts=(1024,4096),seed=seed+500000003,action_chunk=256,inference_rows=65536)
    paths=['scripts/pbs_half_four.py','scripts/pbs_half_exact_search.py','scripts/pbs_half_oracle_audit.py','scripts/pbs69_claim_order_eval.py','scripts/run_pbs_half_four.py']
    atomic_json(OUT/'manifest.json',dict(seed=seed,updates=512,trajectories_per_seat=64,depth='four plies, complete <=12 raises',
        play='retain sampled iterate and matching belief policy through entire block',batch_tuning=bench['selected'],
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in paths}))
    def progress(v):
        atomic_json(OUT/'partial.json',v);atomic_json(OUT/'assessment.json',assessment(v,[1.,1.]))
        torch.save(search.saved_pbs,OUT/'evaluation_pbs.pt')
    log(kind='evaluation_start',total=128)
    record=evaluate_claim_order(search,op,64,log,updates=512,seed=seed,control_provider=controls,cohort_size=16,cohort_callback=progress)
    atomic_json(OUT/'games.json',record);torch.save(search.saved_pbs,OUT/'evaluation_pbs.pt')
    result=assessment(record,[1.,1.]);atomic_json(OUT/'results.json',dict(complete=True,**result))
    z=result['unit_4096'];lines=['**Whole-game evaluation complete.** Each percentage is the research policy\'s win rate against hybrid152k, not exploitability.',
        '', '| Policy | P1 wins [95% CI] | P2 wins [95% CI] |','|---|---:|---:|',
        '| Saved corrected half, two-ply middle |50.674% [49.911,51.438]|50.404% [49.748,51.060]|',
        '| Corrected half, four-ply blocks |'+'|'.join(f"{z['per_seat'][s]:.3f}% [{z['seat_ci95'][s][0]:.3f},{z['seat_ci95'][s][1]:.3f}]" for s in (0,1))+'|',
        '',f"64 trajectories/seat;512 CFR updates. Total {record['seconds']/60:.2f}min, opening {record['opening_seconds']/60:.2f}min, action controls {record['control_seconds']:.2f}s. Independent new streams, not paired gains. No neural fitting occurred."]
    note('\n'.join(lines));search.clear();log(kind='complete',result=result)


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.trial:return trial(a)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if not (OUT/'gate.json').exists():gate();gc.collect();torch.cuda.empty_cache()
    if not (OUT/'benchmark.json').exists() or not json.loads((OUT/'benchmark.json').read_text()).get('complete'):benchmark()
    if not (OUT/'results.json').exists():evaluate()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trial',action='store_true');p.add_argument('--full',action='store_true')
    p.add_argument('--last',type=int,default=20);p.add_argument('--actor',type=int,default=0);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--updates',type=int,default=8);p.add_argument('--result');a=p.parse_args()
    try:main(a)
    except Exception:
        if not a.trial:log(kind='failed',error=traceback.format_exc())
        raise
