"""Finish finite research, run a fixed confirmation, then resume preserved work.

This controls only the known research subprocesses and the two precision PIDs
that were deliberately SIGSTOP-suspended for this study. It never starts a
second precision worker or changes its solver/evaluator source.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_pbs30 import atomic_json
from scripts.merge_pbs_query_cache import merge_cache

OUT=Path('artifacts/pbs_handoff_20261118')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md')


def event(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'confirmation_queue.json',row)
    print(json.dumps(row),flush=True)


def note(text):
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n### '+time.strftime('%H:%M UTC',time.gmtime())+' - confirmation queue\n\n'+text+'\n')


def resume_precision():
    for pid in (11611,11478):
        proc=Path(f'/proc/{pid}')
        if not proc.exists():raise RuntimeError(f'Preserved process {pid} disappeared; refusing to create a replacement')
        if b'run_pbs_d1_precision.py' not in (proc/'cmdline').read_bytes():
            raise RuntimeError(f'PID {pid} no longer identifies the preserved precision job')
        if 'T (stopped)' in (proc/'status').read_text():os.kill(pid,signal.SIGCONT)
    event(kind='precision_resumed',pids=[11611,11478])


def reuse_attacker_work():
    results=[]
    if shutil.disk_usage('.').free<12*2**30:
        note('Skipping optional cache merge: less than 12 GiB free. Original cache remains intact.')
        return
    for seat in (1,2):
        name=f'queries_p{seat}.sqlite'
        try:
            results.append(merge_cache(OUT/name,Path('artifacts/pbs_n006_precision_20261117')/name))
        except Exception as exc:
            # A suspended worker may hold an open write transaction. Never
            # disrupt it or replace rows; resume with its existing cache.
            results.append(dict(seat=seat,merge_skipped=str(exc)))
    atomic_json(OUT/'cache_merge_receipt.json',results)
    note('Reuse verified frozen-attacker query work before resuming precision:\n\n```json\n'+json.dumps(results,indent=2)+'\n```')


def run(a):
    event(kind='waiting_for_smoke',pid=a.wait_pid)
    while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
    smoke=OUT/'records/GROW_confirmation_p1_00001.json'
    if not smoke.exists():raise RuntimeError('Whole-game GROW smoke did not save its result')
    config=json.loads((OUT/'grow_config.json').read_text())
    assert config==dict(fraction=.1,probe_updates=64,passes=4),config
    status=json.loads((OUT/'status.json').read_text())
    assert status['kind']=='complete',status
    # Lock the schedule before observing independent streams 16..63.
    command=[sys.executable,'-u','scripts/run_pbs_handoff_study.py',
        '--games',str(a.games),'--variants','N006','HALF2','HALF4','GROW',
        '--grow-passes','4','--grow-updates','64','--grow-fraction','.1']
    note(f'Launch fixed {a.games}-stream-per-seat handoff comparison. The initial 16 streams are the exploratory pilot; streams 16 onward are reported separately as confirmation. GROW uses four 64-update selection passes, a 10% added-edge budget, and a fresh 512-update final solve. All candidates retain the N006 opening, private linear iterate sampling, whole-block commitment, and the same frozen D1(N006) opponent. This is not own-D1 exploitability. No learned weights change. Results and query caches commit after each trajectory. After completion, resume the original suspended N006 precision campaign.')
    with (OUT/'confirmation_worker.log').open('a') as f:
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        atomic_json(OUT/'worker_pid.json',dict(pid=child.pid))
        event(kind='confirmation_running',pid=child.pid,games_per_seat=a.games,variants=['N006','HALF2','HALF4','GROW'])
        code=child.wait()
    status=json.loads((OUT/'status.json').read_text())
    if code or status.get('kind')!='complete':
        note('Confirmation did not complete: '+json.dumps(dict(exit_code=code,status=status))+'. Saved trajectories remain resumable; prior precision work is being resumed.')
    else:
        note('The fixed handoff comparison completed. Original precision work is resuming; the handoff results remain separate from its own-policy diagnostic.')
    subprocess.run([sys.executable,'scripts/report_pbs_handoff_study.py'],check=False)
    subprocess.run([sys.executable,'scripts/report_pbs_frontier_research.py'],check=False)
    reuse_attacker_work()
    resume_precision()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',required=True,type=int)
    p.add_argument('--games',type=int,default=64);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            receipt=OUT/'confirmation_queue_pid.json'
            if receipt.exists():
                pid=json.loads(receipt.read_text())['pid'];proc=Path(f'/proc/{pid}/cmdline')
                assert not proc.exists() or b'queue_pbs_handoff_confirmation.py' not in proc.read_bytes(),'Queue already running'
            with (OUT/'confirmation_queue.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[s for s in sys.argv[1:] if s!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(receipt,dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
