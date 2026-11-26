"""Measure selective versus complete deeper solves at actual handoff PBSs.

This is a local search diagnostic, not a whole-game strength estimate. All
methods retain every legal action and share the same current-belief HALF0 leaf.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_current_half_learning import CurrentHalfBroadEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree,frontier_features,select_frontiers,half_refutation
from scripts.pbs_half_direct_fast import SeatHalfEngine
from scripts.pbs_d1_precision import save_state
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_frontier_20261118')
SOURCE=Path('artifacts/pbs_handoff_20261118/positions')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md')


def event(**kw):
    value=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'status.json',value)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


def panel(limit):
    chosen=[];seen=set()
    for path in sorted(SOURCE.glob('N006_*.pt')):
        for row in torch.load(path,map_location='cpu',weights_only=False):
            # One first-occurrence PBS per history; values/ranges are not
            # averaged across hidden states. Later repeated PBSs remain saved.
            key=row['history']
            if key in seen:continue
            seen.add(key)
            if 69-row['last']-1<=12:continue
            row=dict(row,source_file=str(path));chosen.append(row)
    # Interleave earlier and later last claims for a small cost-representative
    # screen. This panel is deliberately diagnostic, not reach weighted.
    chosen.sort(key=lambda r:(r['last'],r['history']))
    if len(chosen)>limit:
        ids=torch.linspace(0,len(chosen)-1,limit).round().long().tolist()
        chosen=[chosen[i] for i in ids]
    return chosen


@torch.no_grad()
def run(a):
    d,t,c=setup();net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    rows=panel(a.roots);assert rows,'No actual nonterminal handoff PBSs saved yet'
    save_state(OUT/'panel.pt',rows);report=[]
    for index,row in enumerate(rows):
        destination=OUT/f'root_{index:03d}.pt'
        if destination.exists():
            report.append(torch.load(destination,map_location='cpu',weights_only=False)['summary']);continue
        last,actor=row['last'],row['actor'];x,y=(row[k].to(d.device) for k in ('x','y'))
        shallow=None;features=None;solved={}
        configurations=[('shallow',[]),('full',None)]
        configurations += [(method,method) for method in a.methods]
        for name,extensions in configurations:
            if name=='full':extensions=[m for m in shallow.masks if m.bit_count()==2]
            elif isinstance(extensions,str):
                count=len(features['masks']) if a.edge_budget else max(1,int(len(features['masks'])*a.fraction))
                budget=int(features['cost'].sum()*a.fraction) if a.edge_budget else None
                extensions=select_frontiers(features,count,extensions,seed=1818+index,edge_budget=budget)
            began=time.perf_counter();tree=SelectiveFrontierTree(d,t,last,actor,extensions=extensions)
            event(kind='local_solve_start',root=index,total=len(rows),method=name,last=last,
                public_ply=int(row['history']).bit_count(),edges=tree.e,leaves=len(tree.boundary),updates=a.updates)
            torch.cuda.reset_peak_memory_stats()
            engine_cls=SeatHalfEngine if a.fast else CurrentHalfBroadEngine
            engine=engine_cls(tree,net,1,refresh=4,graph=True,chunk=2048,stable_numerics=True)
            engine.log_every=64
            result=engine.run(x,y,a.updates,values=True,
                log=lambda **kw:event(**(dict(root=index,method=name)|kw)))
            torch.cuda.synchronize();seconds=time.perf_counter()-began
            average=tree.normalize_strategy(engine.sums[0]);degree=int(tree.degrees[0])
            marginal=x*(y@d.T);marginal/=marginal.sum()
            if actor: marginal=y*(x@d);marginal/=marginal.sum()
            root_policy=average[0,:degree].T
            out=dict(name=name,seconds=seconds,edges=tree.e,leaves=len(tree.boundary),
                expansions=len(extensions),peak_gib=torch.cuda.max_memory_allocated()/2**30,
                root_policy=root_policy.cpu(),values=[v.cpu() for v in result['values']],
                marginal=marginal[0].cpu(),claims=tree.column[:degree].cpu(),
                root_entropy=float((-(root_policy.clamp_min(1e-30).log()*root_policy).sum(1)*marginal[0]).sum()))
            if name=='shallow':
                shallow=tree;features=frontier_features(tree,average,x,y)
                if any(m in a.methods for m in ('refute','refute_cf')):
                    tick=time.perf_counter();features['refute']=half_refutation(tree,average,x,y,net)
                    if 'refute_cf' in a.methods:
                        features['refute_cf']=half_refutation(tree,average,x,y,net,counterfactual=True)
                    torch.cuda.synchronize();out['selection_seconds']=time.perf_counter()-tick
                features={k:(v.cpu() if isinstance(v,torch.Tensor) else v) for k,v in features.items()}
            solved[name]=out
            event(kind='local_solve_complete',root=index,method=name,last=last,seconds=seconds,
                edges=tree.e,peak_gib=out['peak_gib'])
            del engine,result,average,tree;gc.collect();torch.cuda.empty_cache()
        reference=solved['full'];comparisons=[]
        for name,z in solved.items():
            tv=float((.5*(z['root_policy']-reference['root_policy']).abs().sum(1)*z['marginal']).sum())
            value_rmse=[float(((z['values'][s]-reference['values'][s]).square().mean()).sqrt()) for s in (0,1)]
            comparisons.append({k:z[k] for k in ('name','seconds','edges','leaves','expansions','peak_gib','root_entropy')}|
                dict(root_tv_to_full=tv,value_rmse_to_full=value_rmse))
        result=dict(index=index,history=row['history'],last=last,public_ply=int(row['history']).bit_count(),
            source=row['source_file'],updates=a.updates,fraction=a.fraction,comparisons=comparisons)
        result['budget_type']='added_edges' if a.edge_budget else 'frontier_count'
        result['selection_seconds']=solved['shallow'].get('selection_seconds',0.)
        save_state(destination,dict(summary=result,position=row,solved=solved,features=features))
        report.append(result);atomic_json(OUT/'results.json',report)
    event(kind='complete',roots=len(report))
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n### '+time.strftime('%H:%M UTC',time.gmtime())+' — actual-PBS expansion screen\n\n')
        budget='extra edges of the full four-ply expansion' if a.edge_budget else 'depth-two frontier count'
        f.write(f'{len(report)} real boundary PBSs; {a.updates} updates per solve; {a.fraction:.0%} of {budget} per selector. Full legal action sets retained. Local agreement with the full four-ply solve is a diagnostic, not a strength certificate.\n\n')
        f.write('| Latest claim | Public ply | Method | Seconds | Edges | Root TV to full |\n|---|---|---|---|---|---|\n')
        for r in report:
            for z in r['comparisons']:
                f.write(f"| {r['last']+1} | {r['public_ply']} | {z['name']} | {z['seconds']:.2f} | {z['edges']:,} | {100*z['root_tv_to_full']:.2f}% |\n")


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=int,default=6)
    p.add_argument('--updates',type=int,default=256);p.add_argument('--fraction',type=float,default=.1)
    p.add_argument('--methods',nargs='+',default=['reach','cf','cost','entropy','random'])
    p.add_argument('--launch',action='store_true');p.add_argument('--wait-pid',type=int)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--fast',action='store_true')
    p.add_argument('--edge-budget',action='store_true')
    a=p.parse_args();OUT=a.out;OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting_for_handoff',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
