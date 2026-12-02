"""Restart only the known research HTTP publisher, preserving every GPU job."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from scripts.run_pbs_context_research import ROOT,OUT,atomic

if __name__=='__main__':
    retired=[]
    for item in Path('/proc').iterdir():
        if not item.name.isdigit():continue
        try:args=(item/'cmdline').read_bytes().split(b'\0')
        except (OSError,PermissionError):continue
        if b'scripts.monitor_pbs_frozen_matrix' not in args:continue
        if b'18813' not in args:continue
        pid=int(item.name);os.kill(pid,signal.SIGTERM);retired.append(pid)
    time.sleep(1)
    with (OUT/'publisher.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_frozen_matrix','--port','18813'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    time.sleep(1);assert p.poll() is None,'Publisher failed; inspect publisher.log'
    atomic(OUT/'publisher.json',dict(pid=p.pid,retired=retired));print(p.pid)
