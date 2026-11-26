"""Launch only a named finite selection study on the authorized research VM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True)
    p.add_argument('--module',choices=['scripts.run_pbs18_selection','scripts.probe_pbs18_expansions',
                                      'scripts.queue_pbs18_selection'],
                   default='scripts.run_pbs18_selection')
    a,extra=p.parse_known_args()
    if not a.name.replace('_','').isalnum():raise ValueError('Simple study name required')
    out=ROOT/'artifacts/pbs18_selection_20261125'/a.name
    out.mkdir(parents=True,exist_ok=True)
    receipt=out/'launch.json'
    if receipt.exists():raise RuntimeError('Study already launched; inspect before resuming')
    with (out/'run.log').open('w') as log:
        command=[sys.executable,'-u','-m',a.module,'--output',str(out),*extra]
        proc=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                              stdin=subprocess.DEVNULL,start_new_session=True)
    receipt.write_text(json.dumps(dict(pid=proc.pid,command=command),indent=2))
    print(receipt.read_text())

if __name__=='__main__':main()
