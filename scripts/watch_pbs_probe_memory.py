"""Stop only a named finite probe before the container's memory OOM limit."""
import argparse
from pathlib import Path
import os
import signal
import time
from scripts.pbs_six_common import event

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pid',type=int,required=True);p.add_argument('--gib',type=float,default=168)
    a=p.parse_args();proc=Path('/proc')/str(a.pid)
    while proc.exists():
        try:cmd=(proc/'cmdline').read_bytes()
        except FileNotFoundError:break
        if b'scripts.probe_pbs_streaming_opening' not in cmd:break
        current=int(Path('/sys/fs/cgroup/memory.current').read_text())
        if current>a.gib*2**30:
            event(stage='finite_probe_memory_stop',pid=a.pid,cgroup_gib=current/2**30,guard_gib=a.gib)
            os.kill(a.pid,signal.SIGINT);break
        time.sleep(3)
