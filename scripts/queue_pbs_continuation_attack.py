"""Finite C4/C2 construction and held-out scoring, then resume prior work."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
from scripts.control_pbs_c4_attacker import main as control
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124/continuation_attack'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-24_12-40-00_c4_c2_continuation_attacker.md'


def update_report():
    lines=['## Production results (automatically updated)','',
           '| Defender | Seat | Independent continuations | Defender win rate, 95% CI |',
           '|---|---|---:|---:|']
    panels={}
    for c in ('C4','C2'):
        for s in (0,1):
            path=OUT/f'{c}_p{s+1}'/'result.json'
            if not path.exists():continue
            r=json.loads(path.read_text());v=r['score'];panels[c,s]=v
            ci=v.get('ci95');label='pending CI' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'
            lines.append(f'| {c} | P{s+1} | {v["n"]} | {v["win_percent"]:.3f}% {label} |')
    for c in ('C4','C2'):
        if all((c,s) in panels and panels[c,s].get('ci95') for s in (0,1)):
            a,b=panels[c,0],panels[c,1];gap=100-a['win_percent']-b['win_percent']
            half=sum(((v['ci95'][1]-v['ci95'][0])/2)**2 for v in (a,b))**.5
            lines+=['',f'{c} attack gap: **{gap:.3f} pp [{gap-half:.3f}, {gap+half:.3f}]**.']
    lines+=['','Sampling intervals are conditional on the frozen constructed attacker; this is not exact exploitability.','']
    marker='<!-- CONTINUATION_ATTACK_RESULTS -->'
    if REPORT.exists():
        text=REPORT.read_text().split(marker)[0]
        tmp=REPORT.with_suffix('.tmp');tmp.write_text(text.rstrip()+'\n\n'+marker+'\n'+'\n'.join(lines));tmp.replace(REPORT)


def main(a):
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        old=json.loads((OUT/'queue.json').read_text()) if (OUT/'queue.json').exists() else {}
        if old.get('owner') and same(old['owner']):raise RuntimeError('An owner is already running')
        with (OUT/'owner.log').open('a') as f:
            cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--workers',str(a.workers),'--games',str(a.games),
                 '--leaves',str(a.leaves),'--rollouts',str(a.rollouts)]
            proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid,command=cmd)));return
    import fcntl
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    control(False)  # Idempotent; verifies the prior owner and scorer remain paused.
    owner=identity(os.getpid());pending=[(c,s) for c in ('C4','C2') for s in (0,1)]
    running={};completed=[];attempts={}
    def publish(stage='running',**extra):
        value=dict(stage=stage,owner=owner,utc=utc(),games=a.games,leaves_per_pass=a.leaves,
                   rollouts_per_leaf=a.rollouts,passes=2,workers=a.workers,
                   pending=pending,completed=completed,
                   running=[dict(candidate=c,defender=s,pid=r[0].pid) for (c,s),r in running.items()],**extra)
        atomic(OUT/'queue.json',value);return value
    publish()
    while pending or running:
        while pending and len(running)<a.workers:
            if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('Less than 8 GiB free; prior work stays paused')
            c,s=pending.pop(0);result=OUT/f'{c}_p{s+1}'/'result.json'
            if result.exists():
                record=json.loads(result.read_text())
                if record.get('stage')=='complete' and record.get('score',{}).get('n',0)>=a.games:
                    completed.append((c,s));continue
            attempts[c,s]=attempts.get((c,s),0)+1
            f=(OUT/f'{c}_p{s+1}.log').open('a')
            cmd=[sys.executable,'-u','scripts/run_pbs_continuation_attack.py','--candidate',c,'--defender',str(s),
                 '--leaves',str(a.leaves),'--rollouts',str(a.rollouts),'--passes','2','--games',str(a.games)]
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            running[c,s]=(p,f);publish()
            # Stagger large opening loads; separate workers then share the GPU.
            time.sleep(10)
        for job,(p,f) in list(running.items()):
            code=p.poll()
            if code is None:continue
            f.close();del running[job]
            c,s=job;result=OUT/f'{c}_p{s+1}'/'result.json'
            record=json.loads(result.read_text()) if result.exists() else {}
            ok=code==0 and record.get('stage')=='complete' and record.get('score',{}).get('n',0)>=a.games
            if ok:completed.append(job);update_report()
            elif attempts[job]<2:pending.append(job)
            else:
                # Other successful work can finish, but never resume old queues
                # merely because this owner encounters an error.
                publish('failed',error=f'{job} failed twice, exit {code}; saved progress retained')
                raise RuntimeError(f'{job} failed twice; prior work remains paused')
            publish()
        if running:time.sleep(5)
    assert len(completed)==4
    update_report()
    publish('evaluations_complete')
    control(True)
    publish('complete',resumed_prior_evaluations=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    p.add_argument('--workers',type=int,default=2);p.add_argument('--games',type=int,default=512)
    p.add_argument('--leaves',type=int,default=32);p.add_argument('--rollouts',type=int,default=32)
    a=p.parse_args()
    try:main(a)
    except Exception:
        path=OUT/'queue.json';row=json.loads(path.read_text()) if path.exists() else {}
        row.update(stage='failed',utc=utc(),error=traceback.format_exc());atomic(path,row);raise
