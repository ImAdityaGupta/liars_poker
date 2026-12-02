"""Detach a single duel scorer after the transferred export is present."""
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
        if b'scripts.queue_six_duel' in words:pids.append(int(path.parent.name))
    if not pids:
        atomic(OUT/'queue.json',dict(stage='queued',left='six4685',right='source2580'))
        with (OUT/'launcher.log').open('ab',buffering=0) as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_six_duel','--source',a.source],
                cwd=ROOT,env=os.environ,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        pids=[child.pid]
    result=dict(pids=pids,source=a.source);atomic(OUT/'launch.json',result);print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);main(p.parse_args())
