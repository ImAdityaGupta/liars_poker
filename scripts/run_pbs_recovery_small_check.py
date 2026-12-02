"""Bounded correctness check alongside suspended, RAM-preserved recovery."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT

def matching(pid):
    path=Path(f'/proc/{pid}/cmdline')
    return path.exists() and b'scripts.run_pbs_uniform_six' in path.read_bytes()

def main(a):
    if a.watch_pid:
        end=time.monotonic()+a.seconds
        while time.monotonic()<end:
            if not matching(a.watch_pid):return
            time.sleep(5)
        if matching(a.watch_pid):os.kill(a.watch_pid,signal.SIGCONT)
        return
    receipt=json.loads((OUT/'production_uniform6_10m_v1/launch.json').read_text());pid=receipt['pid']
    assert matching(pid),'Production identity mismatch'
    log=OUT/('recovery_real_trace_check.log' if a.real_trace else f'compact_recovery_check_v2_k{a.claims}{"_graph" if a.graph else ""}.log')
    guard=subprocess.Popen([sys.executable,'-m','scripts.run_pbs_recovery_small_check','--watch-pid',str(pid),'--seconds','400'],
        stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
    os.kill(pid,signal.SIGSTOP)
    try:
        with log.open('wb') as f:
            command=([sys.executable,'-u','-m','scripts.check_pbs_recovery_trace'] if a.real_trace else
                     [sys.executable,'-u','-m','scripts.check_pbs_compact_recovery_v2','--claims',str(a.claims)]+(['--graph'] if a.graph else []))
            child=subprocess.run(command,
                stdout=f,stderr=subprocess.STDOUT,timeout=360)
        print(json.dumps(dict(test_exit=child.returncode,log=str(log))),flush=True)
    finally:
        if matching(pid):os.kill(pid,signal.SIGCONT)
        guard.terminate();guard.wait(timeout=10)
        print(json.dumps(dict(recovery_resumed=True,pid=pid)),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--watch-pid',type=int);p.add_argument('--seconds',type=int,default=400);p.add_argument('--claims',type=int,default=13);p.add_argument('--graph',action='store_true');p.add_argument('--real-trace',action='store_true');main(p.parse_args())
