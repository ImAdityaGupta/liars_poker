"""Finite engineering checks; failures are recorded independently."""
import os
from pathlib import Path
import subprocess
import sys
import time
import argparse
from scripts.pbs_six_common import OUT,atomic,event


def main(phase=1):
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[('replay','scripts.check_pbs_six_replay',[]),
          ('topology','scripts.check_pbs_combinatorial',[]),
          ('partition','scripts.check_pbs_partition',['--updates','1','8','32','128']),
          ('precision','scripts.probe_pbs_regret_precision',[]),
          ('six_state','scripts.probe_pbs_six_state',['--last','38','--depth','6','--updates','16','128','512','2048'])]
    if phase==2:
        jobs=[('matmul','scripts.benchmark_pbs_game_matmul',[]),
              ('transport','scripts.benchmark_pbs_state_transport',[]),
              ('early_precision','scripts.probe_pbs_regret_precision',['--last','8'])]
    if phase==3:
        jobs=[('matmul2','scripts.benchmark_pbs_game_matmul',[]),
              ('gpu_state2','scripts.check_pbs_gpu_state',[]),
              ('streaming2','scripts.check_pbs_streaming_opening',[]),
              ('trace_recovery','scripts.check_pbs_trace_recovery',[]),
              ('nvcomp','scripts.benchmark_pbs_nvcomp',[]),
              ('medium_stream','scripts.probe_pbs_streaming_opening',['--tag','medium_37_v1'])]
    results=[]
    for name,module,args in jobs:
        if name=='medium_stream' and any(r['exit_code'] for r in results if r['name'] in ('gpu_state2','streaming2','trace_recovery')):
            event(stage='engineering_gate_blocked',name=name,results=results);continue
        cmd=[sys.executable,'-u','-m',module]+args
        with (OUT/f'{name}.log').open('w') as log:
            child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            event(stage='engineering_check',name=name,pid=child.pid,command=cmd)
            start=time.perf_counter();code=child.wait()
        row=dict(name=name,exit_code=code,seconds=time.perf_counter()-start)
        results.append(row);atomic(OUT/f'checks{phase}.json',dict(results=results))
        event(stage='engineering_check_finished',**row)
    event(stage='engineering_checks_complete',results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',type=int,default=1);main(p.parse_args().phase)
