"""Keep the two local Markdown matrices synchronized with saved GPU results."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.request import urlopen
from scripts.pbs_frozen_matrix_report import markdown

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-26_01-00-00_frozen_policy_matchup_matrices.md'
DATA=ROOT/'docs/data/pbs_frozen_matrix_20261126.json'
MARKER='<!-- LIVE_FROZEN_MATRICES -->'


def once():
    with urlopen('http://localhost:18113/api/matrix',timeout=20) as r:d=json.load(r)
    temp=DATA.with_suffix('.tmp');temp.write_text(json.dumps(d,indent=2),encoding='utf8');temp.replace(DATA)
    old=REPORT.read_text(encoding='utf8').split(MARKER)[0]
    temp=REPORT.with_suffix('.tmp');temp.write_text(old+MARKER+'\n\n'+markdown(d),encoding='utf8');temp.replace(REPORT)
    print(json.dumps(dict(utc=d['utc'],state=d['state'],stage=d['status'].get('stage'))),flush=True)
    return d['state']


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        folder=ROOT/'artifacts/frozen_matrix_20261126';folder.mkdir(exist_ok=True)
        with (folder/'mirror.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.watch_pbs_frozen_matrix'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        print(child.pid)
    else:
        while True:
            try:
                state=once()
                if a.once or state=='complete':break
            except (OSError,ValueError,KeyError) as e:
                print(str(e),flush=True)
                if a.once:raise
            time.sleep(45)
