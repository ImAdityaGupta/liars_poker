"""Collect more cheap CPU inputs alongside GPU labeling, with separate logs."""
import os,sys,json,subprocess
from pathlib import Path
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

if __name__=='__main__':
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.pbs_six_frontier_study' in cmd and b'collect' in cmd:raise RuntimeError('Collector already running')
    command=[sys.executable,'-m','scripts.pbs_six_frontier_study','collect','--games','262144',
        '--per-hand','128','--collection-tag','expanded','--save-groups','32']
    with (OUT/'expanded_collection.log').open('ab',buffering=0) as f:
        p=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    row=dict(pid=p.pid,command=command,cuda=False);atomic(OUT/'expanded_collection_launch.json',row);print(json.dumps(row))
