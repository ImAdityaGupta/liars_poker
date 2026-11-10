"""Bounded crash recovery for the approved overnight job; never overrides PAUSE."""
import json, subprocess, time
from pathlib import Path

ROOT=Path('/root/liars_poker')
OUT=ROOT/'artifacts/pbs30_20261104/main'


def main():
    retries=0
    while True:
        live=subprocess.run(['pgrep','-f','^/venv/main/bin/python scripts/run_pbs30.py'],capture_output=True).returncode==0
        if live:
            time.sleep(30)
            continue
        try:state=json.loads((OUT/'status.json').read_text())
        except (OSError,ValueError):state={}
        if (OUT/'PAUSE').exists() or state.get('kind') in ('paused','disk_guard','complete'):
            print('Stopped normally: '+state.get('kind','PAUSE'),flush=True)
            return
        if retries>=3 or not (OUT/'checkpoint.pt').exists():
            print('Stopped: recovery limit or no completed checkpoint; inspect run.log',flush=True)
            return
        retries+=1
        print(f'Recovering from last completed checkpoint, attempt {retries}/3',flush=True)
        subprocess.run(['bash','scripts/start_pbs30.sh'],cwd=ROOT)
        time.sleep(30)


if __name__=='__main__':main()
