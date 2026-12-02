"""Finish the running precision gate, then measure storage/transport."""
import os
import subprocess
import sys
import time
import psutil
from scripts.pbs_six_common import OUT,atomic,event


def main():
    while True:
        active=[]
        for p in psutil.process_iter(['pid','cmdline']):
            cmd=p.info.get('cmdline') or []
            if p.pid!=os.getpid() and 'scripts.probe_pbs_regret_precision' in cmd:active.append(p.pid)
        if not active:break
        event(stage='storage_waiting_for_precision',pids=active);time.sleep(20)
    results=[]
    jobs=[('frame_transport','scripts.benchmark_pbs_frame_transport',[]),
          ('storage_layout','scripts.benchmark_pbs_storage_layout',[])]
    for name,module,args in jobs:
        cmd=[sys.executable,'-u','-m',module,*args];start=time.perf_counter()
        with (OUT/f'{name}.log').open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            event(stage='storage_check',name=name,pid=child.pid);code=child.wait()
        row=dict(name=name,exit_code=code,seconds=time.perf_counter()-start)
        results.append(row);atomic(OUT/'storage_checks.json',dict(rows=results));event(stage='storage_check_finished',**row)


if __name__=='__main__':main()
