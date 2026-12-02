"""Bounded serial validation; no training or duplicate GPU work after completion."""
import subprocess
import sys
from pathlib import Path
from scripts.pbs_six_common import OUT,atomic


def main():
    jobs=[('immutable_trace','scripts.check_pbs_checkpoint_cycle',['--tag','checkpoint_cycle_small_v2']),
          ('full_crash_cycle','scripts.check_pbs_checkpoint_cycle',['--tag','checkpoint_cycle_full_v2','--full']),
          ('failure_guards','scripts.check_pbs_direct_checkpoint',[]),
          ('archive','scripts.pack_pbs_checkpoint_cycle',[])]
    for label,module,args in jobs:
        atomic(OUT/'checkpoint_cycle_queue.json',dict(stage=label))
        print(label,flush=True)
        result=subprocess.run([sys.executable,'-u','-m',module,*args])
        if result.returncode:
            atomic(OUT/'checkpoint_cycle_queue.json',dict(stage='failed',job=label,exit=result.returncode))
            raise RuntimeError(f'{label} failed: {result.returncode}')
    atomic(OUT/'checkpoint_cycle_queue.json',dict(stage='complete',passed=True))


if __name__=='__main__':main()
