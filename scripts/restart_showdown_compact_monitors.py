"""Restart only read-only monitors after a payload change."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path('/root/liars_poker')
sys.path.insert(0,str(ROOT))
from scripts.monitor_showdown_rotation import ViewCache

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,choices=(18804,18805),required=True);a=p.parse_args()
    if a.port==18804:
        root=ROOT/'artifacts/showdown_rank6_rotation_20261028';session='showdown_r6_monitor'
        games=['2v4-hybrid','3v3-hybrid','2v5-hybrid','5v2-hybrid','4v2-hybrid','2v3-hybrid','3v2']
    else:
        root=ROOT/'artifacts/showdown_rank6_hybrid34_20261029';session='showdown_hybrid34_monitor'
        games=['4v3-hybrid','5v3-hybrid','3v5-hybrid','3v4-hybrid']
    cache=ViewCache(root,games);cache.refresh()
    raw,compressed=cache.responses['/views']
    print(json.dumps(dict(port=a.port,raw_bytes=len(raw),compressed_bytes=len(compressed))),flush=True)
    subprocess.run(['tmux','kill-session','-t',session],check=True)
    cmd=f'{sys.executable} -u scripts/monitor_showdown_rotation.py --root {root} --port {a.port} --visit-minutes 60 --games {" ".join(games)} >>{root}/monitor.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,cmd],cwd=ROOT,check=True)
