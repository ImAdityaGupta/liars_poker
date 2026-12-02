"""Detach one G0 scorer, preserving any existing active worker."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic


def main(a):
    pids=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:words=path.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.queue_six_g0' in words:pids.append(int(path.parent.name))
    if not pids:
        atomic(OUT/'queue.json',dict(stage='queued',tag=a.tag))
        args=[sys.executable,'-u','-m','scripts.queue_six_g0','--source',a.source,'--tag',a.tag]
        if a.wait_complete:args+=['--wait-complete',a.wait_complete]
        with (OUT/'launcher.log').open('ab',buffering=0) as f:
            child=subprocess.Popen(args,cwd=ROOT,env=os.environ,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        pids=[child.pid]
    result=dict(pids=pids,source=a.source,tag=a.tag)
    atomic(OUT/'launch.json',result);print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--tag',required=True)
    p.add_argument('--wait-complete');main(p.parse_args())
