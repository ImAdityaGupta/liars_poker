"""Bounded final average-storage validation; does not touch production data."""
import os
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic


def main():
    tag='online_average_final_gate_20261130';folder=OUT/tag
    folder.mkdir(parents=True,exist_ok=True);results=[]
    jobs=[('crash',[sys.executable,'-u','-m','scripts.check_pbs_checkpoint_cycle',
                    '--tag','online_average_crash_20261130','--online-average']),
          ('full_async',[sys.executable,'-u','-m','scripts.benchmark_pbs_online_average',
                         '--updates','6','--chunk','134217728','--tag','online_average_async_full_20261130'])]
    for name,command in jobs:
        start=time.perf_counter()
        with (folder/f'{name}.log').open('w') as log:
            result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
        results.append(dict(name=name,exit_code=result.returncode,seconds=time.perf_counter()-start))
        atomic(folder/'results.json',dict(results=results));print(results[-1],flush=True)
        if result.returncode:raise RuntimeError(f'{name} failed; production remains paused')


if __name__=='__main__':main()
