"""Compare the half-leaf solver to ordinary CFR+ on its explicit game."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_call_depth import LayerCallDepthEngine
from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
from scripts.pbs_call_teacher_research import append_report
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available();d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    q=torch.load('artifacts/pbs_call_teacher_20261115/diagnosis/panel.pt',map_location='cpu',weights_only=False)
    chosen=sorted(q['last'].unique().tolist());chosen=[chosen[i] for i in torch.linspace(0,len(chosen)-1,8).long().tolist()]
    rows=[];start=time.perf_counter()
    def log(**kw):
        event=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    for last in chosen:
        ix=torch.where(q['last']==last)[0][:1];x=q['x'][ix].cuda();y=q['y'][ix].cuda()
        for actor in (0,1):
            xx,yy=(x,y) if actor==0 else (y,x)
            tree=HalfExtensionTree(d,t,last,actor);short=SharedMassTree(d,t,last,actor,depth=2)
            for updates in (128,512,2048):
                e=SimpleLeafEngine(short,net,1,mode='half',graph=True);rr=e.run(xx,yy,updates)
                p=e.pack(*e.averages[0]);full=extend_half_policy(tree,short,p,xx,yy,net.call_payoff)
                actual=tree.evaluate(full,xx,yy)
                parity=max(float((rr['values'][s]-actual['values'][s]).abs().max()) for s in (0,1))
                assert parity<1e-4,(last,actor,updates,parity)
                del e,rr,p,full;gc.collect();torch.cuda.empty_cache()
                e=LayerCallDepthEngine(tree,1,graph=True);reference=e.run(xx,yy,updates,values=True)
                record=dict(last=last,actor=actor,updates=updates,
                    leaf_solver_gap=float(actual['gap_percent'][0]),explicit_gap=float(reference['gap_percent'][0]),
                    leaf_ev=float(actual['ev'][0]),explicit_ev=float(reference['ev'][0]),value_parity=parity)
                rows.append(record);atomic_json(out/'results.json',dict(rows=rows,complete=False));log(kind='result',**record)
                del e,reference,actual;gc.collect();torch.cuda.empty_cache()
    result=dict(rows=rows,complete=True,seconds=time.perf_counter()-start);atomic_json(out/'results.json',result)
    lines=['Explicit half-mixture game comparison completed. These gaps are exact best responses **inside the same restricted game**, not full-game exploitability.',
           '', '| Updates | Half-leaf CFR-AVG mean gap (%) | Explicit-game CFR+ mean gap (%) |','|---|---:|---:|']
    for u in (128,512,2048):
        r=[z for z in rows if z['updates']==u]
        lines.append(f"| {u} | {sum(z['leaf_solver_gap'] for z in r)/len(r):.6f} | {sum(z['explicit_gap'] for z in r)/len(r):.6f} |")
    append_report('\n'.join(lines));log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115/explicit_half')
    p.add_argument('--detach',action='store_true');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',*[v for v in sys.argv if v!='--detach']],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)));raise SystemExit
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
