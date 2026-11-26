"""Measure complete-tail solves with a quantified private-hand mass budget."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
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
from scripts.pbs_compact_hands import compact_game,gap_bound_percent
from scripts.pbs_call_depth import CallTree
from scripts.pbs_terminal_memory import solve_terminal_reference
from scripts.run_pbs_tail_oracle_study import scalar_score
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_compact_terminal_20261118')


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',v);print(json.dumps(v),flush=True)


@torch.no_grad()
def run():
    d,t,c=setup();positions=[];results=[]
    for path in sorted(Path('artifacts/pbs_handoff_20261118/positions').glob('N006_*.pt')):
        positions+=torch.load(path,map_location='cpu',weights_only=False)
    for last in (55,48,47):
        row=next(r for r in positions if r['last']==last)
        x,y=(row[k].to(d.device) for k in ('x','y'))
        for budget in (1e-6,1e-4):
            began=time.perf_counter();dd,tt,xx,yy,m=compact_game(d,t,x,y,budget)
            event(kind='compact_terminal_start',last=last,remaining=68-last,hands=len(dd),budget=budget,
                discarded_mass=m['discarded_mass'])
            estimated=((1<<(69-last))-1)*len(dd)*4*11+2**30
            free,_=torch.cuda.mem_get_info()
            if estimated>free*.95:
                event(kind='case_skipped_memory_envelope',last=last,budget=budget,
                    estimated_gib=estimated/2**30,free_gib=free/2**30)
                continue
            torch.cuda.reset_peak_memory_stats()
            tree=CallTree(dd,tt,last,0,depth=70-last)
            p,cert=solve_terminal_reference(tree,xx,yy,2048,log=event)
            record=dict(last=last,history=row['history'],public_ply=int(row['history']).bit_count(),remaining=68-last,
                budget=budget,hands=[len(m['p1']),len(m['p2'])],padded_hands=len(dd),discarded_mass=m['discarded_mass'],
                seconds=time.perf_counter()-began,peak_gib=torch.cuda.max_memory_allocated()/2**30,
                kept_certificate=scalar_score(cert),full_conditional_gap_bound_pp=float(gap_bound_percent(cert['gap_percent'],m['discarded_mass'])))
            results.append(record);atomic_json(OUT/'results.json',results);event(kind='compact_terminal_complete',**record)
            del p,tree;gc.collect();torch.cuda.empty_cache()
    event(kind='complete',cases=len(results))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            run()
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
