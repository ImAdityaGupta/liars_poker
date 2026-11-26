"""Finite saved-data comparison: exact opening plus integrated tail baselines."""
import argparse
import gc
import json
import math
import statistics as st
import subprocess
import sys
import time
import torch
from scripts.run_pbs_opening_precision import ROOT,OLD,OUT,load_rows_only,event
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_exact_opening import ExactOpening,FrozenOpeningRows,frontier_baselines


@torch.no_grad()
def run():
    from scripts.run_pbs_five_search import setup
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    d,t,c,net=setup();plan=load_rows_only(OLD/'opening_8192')
    matrix=(net.call_utility+net.correction).clamp(-1,1)
    results=[]
    for seat in (1,0):
        rows=FrozenOpeningRows(plan,seat,d.device)
        for prefix in (0,1,2):
            started=time.perf_counter()
            exact=ExactOpening(rows,d,t,seat,prefix)
            info=exact.integrate()
            saved=json.loads((OUT/f'controls_8192_p{seat+1}_n{prefix}.json').read_text())
            tail=[r for r in saved['records'] if r['tail']]
            ids={r.history:i for i,r in enumerate(exact.frontier)}
            values=frontier_baselines(exact.frontier,d,t,matrix,seat).cpu()
            mass=torch.tensor([r.mass for r in exact.frontier],dtype=torch.float64)
            estimates=[]
            for col,name in enumerate(('call','call_or_M')):
                integrated=float((mass*values[:,col]).sum())
                residual=[r['suffix_controlled']-float(values[ids[r['history']],col]) for r in tail]
                mean=info['win_contribution']+integrated+info['tail_mass']*st.mean(residual)
                half=1.96*info['tail_mass']*math.sqrt(st.variance(residual)/len(residual))
                estimates.append(dict(baseline=name,win_percent=100*mean,half_pp=100*half,
                    ci95=[100*(mean-half),100*(mean+half)],
                    n_for_half_pp_025=math.ceil(len(tail)*(100*half/.25)**2)))
            result=dict(seat=seat,prefix=prefix,tail_games=len(tail),tail_mass=info['tail_mass'],
                seconds=time.perf_counter()-started,estimates=estimates,
                old_score=saved['result']['old_score'],suffix_only=saved['result'])
            results.append(result)
            atomic(OUT/'baseline_summary.json',dict(utc=utc(),results=results))
            event(stage='baseline_panel_complete',**result)
            del exact,values,mass
            gc.collect();torch.cuda.empty_cache()
        del rows
    event(stage='baseline_screen_complete',panels=len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        with (OUT/'baseline_screen.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u','-m','scripts.screen_pbs_opening_baselines'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        atomic(OUT/'baseline_launch.json',dict(pid=proc.pid,utc=utc()));print(proc.pid)
    else:run()
