"""Finite exact-current versus modified-average half-leaf audit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_oracle_audit import HalfOracleEngine
from scripts.pbs_half_explicit_game import HalfExtensionTree,extend_half_policy
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_call_depth import LayerCallDepthEngine
from scripts.pbs_call_teacher_research import append_report
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available();d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    q=torch.load('artifacts/pbs_call_teacher_20261115/diagnosis/panel.pt',map_location='cpu',weights_only=False)
    rows=[];start=time.perf_counter()
    path=out/'results.json'
    if path.exists():rows=json.loads(path.read_text()).get('rows',[])
    done={(r['last'],r['actor'],r['updates'],r['mode']) for r in rows}
    def log(**kw):
        z=dict(**kw,elapsed=time.perf_counter()-start,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',z)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
        print(json.dumps(z),flush=True)
    # Three real early/middle PBSs and their seat mirrors. The comparison
    # isolates algorithms; it is deliberately not a visitation-weighted score.
    for target in (6,20,35):
        last=int(q['last'][(q['last']-target).abs().argmin()])
        ix=torch.where(q['last']==last)[0][:1];x=q['x'][ix].cuda();y=q['y'][ix].cuda()
        for actor in (0,1):
            xx,yy=(x,y) if actor==0 else (y,x)
            tree=HalfExtensionTree(d,t,last,actor);short=SharedMassTree(d,t,last,actor,depth=2)
            for updates in (128,512,2048):
                for mode in ('explicit','modified','modified_linear_regret','current','average_exact'):
                    if (last,actor,updates,mode) in done:continue
                    if mode=='explicit':
                        e=LayerCallDepthEngine(tree,1,graph=True);actual=e.run(xx,yy,updates,values=True)
                        full=tree.normalize_strategy(e.sums);values=actual['values']
                    else:
                        e=HalfOracleEngine(short,net,1,oracle_mode=mode,graph=True)
                        result=e.run(xx,yy,updates);p=e.pack(*e.averages[0])
                        full=extend_half_policy(tree,short,p,xx,yy,net.call_payoff)
                        actual=tree.evaluate(full,xx,yy);values=result['values']
                    reach=tree.reaches(full,xx,yy);mass=(xx*(yy@d.T)).sum(1)
                    br=[]
                    for seat in (0,1):
                        v,_=tree.backup(full,reach,br=seat)
                        br.append(float((v[seat][:,0]*(xx if seat==0 else yy)).sum(1)/mass))
                    # Near-tied optimal suffix actions can differ under float32
                    # contraction order. Report per-hand parity, and gate on
                    # the scalar profile EV, which is invariant to such ties.
                    ev=float((values[0]*xx*(yy@d.T)).sum(1)/mass)
                    parity=max(float((values[s]-actual['values'][s]).abs().max()) for s in (0,1))
                    ev_error=abs(ev-float(actual['ev'][0]));assert ev_error<1e-5,(last,mode,ev_error)
                    z=dict(last=last,actor=actor,updates=updates,mode=mode,gap_percent=float(actual['gap_percent'][0]),
                        ev=float(actual['ev'][0]),br0=br[0],br1=br[1],conditional_parity=parity,ev_parity=ev_error)
                    rows.append(z);atomic_json(path,dict(rows=rows,complete=False));log(kind='result',**z)
                    del e,full,actual,values,reach;gc.collect();torch.cuda.empty_cache()
    atomic_json(path,dict(rows=rows,complete=True,seconds=time.perf_counter()-start))
    lines=['Oracle solver audit completed. Exact restricted-game gaps; full-game strength is not measured here.',
        '', '| Mode | 128 updates | 512 updates | 2048 updates |','|---|---:|---:|---:|']
    for mode in ('explicit','modified','modified_linear_regret','current','average_exact'):
        vals=[]
        for n in (128,512,2048):
            r=[z['gap_percent'] for z in rows if z['mode']==mode and z['updates']==n];vals.append(sum(r)/len(r))
        lines.append('| '+mode+' | '+' | '.join(f'{v:.4f}%' for v in vals)+' |')
    append_report('\n'.join(lines));log(kind='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs_call_teacher_20261115/oracle_modes');a=p.parse_args()
    try:main(a)
    except Exception:
        Path(a.out).mkdir(parents=True,exist_ok=True);atomic_json(Path(a.out)/'failed.json',dict(error=traceback.format_exc()));raise
