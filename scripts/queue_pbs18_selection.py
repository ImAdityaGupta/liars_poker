"""Finite follow-ups selected after the first exact selection screen."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
from scripts.run_pbs18_persistent import atomic

ROOT=Path(__file__).resolve().parents[1]

def main(a):
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    base=ROOT/'artifacts/pbs18_selection_20261125'
    def event(stage,**kw):
        r=dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw)
        atomic(out/'status.json',r);print(json.dumps(r),flush=True)
    if a.wait_for:
        event('waiting',study=a.wait_for);start=time.monotonic()
        while True:
            path=base/a.wait_for/'status.json'
            s=json.loads(path.read_text()) if path.exists() else {}
            if s.get('stage')=='complete':break
            if s.get('stage')=='failed':raise RuntimeError(f'Preceding study failed: {a.wait_for}')
            if time.monotonic()-start>1800:raise TimeoutError('Preceding study exceeded 30 minutes')
            time.sleep(5)
    tasks=[
        ('sweep64','scripts.run_pbs18_selection',['--budgets','4096','5714','--rules','reach','damage','--selection-updates','64']),
        ('middle16','scripts.run_pbs18_selection',['--budgets','5714']),
        ('exposure16','scripts.run_pbs18_selection',['--budgets','4096','5714','--rules','continue','continue_response']),
        ('probes_reach','scripts.probe_pbs18_expansions',['--checkpoint',str(base/'main_v2/reach_b4096_s16/warm512.pt')]),
        ('probes_damage','scripts.probe_pbs18_expansions',['--checkpoint',str(base/'main_v2/damage_b4096_s16/warm512.pt')]),
        ('history16','scripts.run_pbs18_selection',['--budgets','4096','5714','--rules','reach','damage','--selection-average','historical']),
        ('explore16','scripts.run_pbs18_selection',['--budgets','4096','5714','--rules','explore']),
        ('explore64','scripts.run_pbs18_selection',['--budgets','4096','5714','--rules','explore','--selection-updates','64']),
    ]
    for name,module,extra in tasks:
        dest=base/name;dest.mkdir(parents=True,exist_ok=True)
        state=dest/'status.json'
        if state.exists() and json.loads(state.read_text()).get('stage')=='complete':
            event('reused',study=name);continue
        if (dest/'results.json').exists():raise RuntimeError(f'Partial results require review: {name}')
        command=[sys.executable,'-u','-m',module,'--output',str(dest),*extra]
        with (dest/'run.log').open('w') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            event('running',study=name,pid=child.pid,command=command)
            code=child.wait()
        if code:raise RuntimeError(f'{name} failed, code {code}; results preserved')
        event('finished',study=name)
    event('complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--wait-for')
    a=p.parse_args()
    try:main(a)
    except Exception as ex:
        atomic(Path(a.output)/'status.json',dict(stage='failed',error=str(ex)));raise
