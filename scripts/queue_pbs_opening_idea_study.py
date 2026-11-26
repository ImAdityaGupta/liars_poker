"""Finite opening study; suspend and automatically restore the live learner."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'opening_idea_study_20261122'
RUN=LAB/'matrix_cycles_richer_20261122'


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def proc(pid):
    p=Path(f'/proc/{pid}')
    return (p/'cmdline').read_bytes(),(p/'stat').read_text().rsplit(')',1)[1].split()[0]


def watchdog(pid,owner):
    # Exit of the coordinator (including interruption) must never leave the
    # costly learner permanently SIGSTOPped. Bounded coordinator child jobs.
    for _ in range(2160):
        time.sleep(5)
        try:
            _,state=proc(owner)
            if state=='Z':break
        except OSError:break
    try:
        cmd,_=proc(pid)
        if b'run_pbs_sog_matrix_cycles.py' in cmd:os.kill(pid,signal.SIGCONT)
    except ProcessLookupError:pass


def main(a):
    cmd,state=proc(a.worker)
    assert RUN.name.encode() in cmd and b'run_pbs_sog_matrix_cycles.py' in cmd
    assert state not in ('T','t','Z'),'Another owner has paused this worker'
    active=json.loads((LAB/'dashboard_active.json').read_text())
    paused=False;guard=None
    def state_event(**v):
        atomic(OUT/'queue.json',dict(pid=os.getpid(),worker=a.worker,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v))
    def child(mode,name,arm='projected_payoff',extra=4096,depth=2,updates=4096,games=64,bpe=0):
        args=[sys.executable,'-u','scripts/run_pbs_opening_idea_study.py',mode,'--name',name,
            '--source',f'matrix_fit_review_20261122/{arm}.pt','--extra',str(extra),'--depth',str(depth),
            '--updates',str(updates),'--games',str(games),'--bytes-per-edge',str(bpe)]
        state_event(stage='running',candidate=name,mode=mode,command=args)
        with (OUT/f'{name}_{mode}.log').open('a') as f:
            result=subprocess.run(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,timeout=3600)
        if result.returncode:raise RuntimeError(f'{name}/{mode}: exit {result.returncode}; see saved log')
    try:
        atomic(OUT/'pause_receipt.json',dict(worker=a.worker,cmd=cmd.decode().replace('\0',' '),
            status=json.loads((RUN/'status.json').read_text()),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        guard=subprocess.Popen([sys.executable,__file__,'--watchdog',str(a.worker),str(os.getpid())],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        os.kill(a.worker,signal.SIGSTOP);paused=True
        atomic(LAB/'dashboard_active.json',dict(active,phase='studies',study=OUT.name,
            study_description='Frozen cycle21 fitting candidates; identical later resolver, larger literal openings. The learner is preserved in memory.',
            pause_kind='in_memory'))
        child('gate','cache_gate')
        child('opening','raw4k','raw_existing')
        child('opening','projected4k')
        child('opening','projected64k',extra=65536,updates=4096)
        summary=json.loads((OUT/'projected64k/opening_summary.json').read_text())
        # A conservative measured peak/edge projection plus 2 GiB headroom.
        bpe=summary['peak_reserved_gib']*2**30/summary['edges']*1.15
        child('opening','projected256k_probe',extra=262144,updates=128,bpe=bpe)
        child('opening','full4_probe',extra=0,depth=4,updates=128,bpe=bpe)
        for name,arm,extra in [('raw4k','raw_existing',4096),('projected4k','projected_payoff',4096),
                              ('projected64k','projected_payoff',65536)]:
            child('score',name,arm,extra=extra,games=64)
        state_event(stage='complete',reason='Opening feasibility and three paired-seed 64/seat screens complete')
    except Exception:
        state_event(stage='failed',error=traceback.format_exc());raise
    finally:
        if paused:
            os.kill(a.worker,signal.SIGCONT)
            atomic(OUT/'resume_receipt.json',dict(worker=a.worker,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        atomic(LAB/'dashboard_active.json',dict(active,last_study=OUT.name))
        if guard is not None:guard.terminate()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=274864)
    p.add_argument('--launch',action='store_true');p.add_argument('--watchdog',nargs=2,type=int)
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    if a.watchdog:watchdog(*a.watchdog)
    elif a.launch:
        with (OUT/'coordinator.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(a.worker)],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'launch.json',dict(pid=q.pid));print(json.dumps(dict(pid=q.pid)))
    else:main(a)
