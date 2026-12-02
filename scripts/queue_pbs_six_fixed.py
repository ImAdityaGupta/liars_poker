"""Numerical gates, full fixed12 capacity, then the long early precision check."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def main():
    jobs=[('gpu_state3','scripts.check_pbs_gpu_state',[]),
          ('growth','scripts.check_pbs_stream_overlay',['--grow']),
          ('trace_recovery2','scripts.check_pbs_trace_recovery',[]),
          ('full_fixed12','scripts.probe_pbs_streaming_opening',['--claims','69','--updates','2',
              '--algorithm','ANS','--precision','fixed12','--tag','full69_fixed12_v1']),
          ('early_fixed12','scripts.probe_pbs_regret_precision',['--last','8','--precisions','f32','fixed12','--tag','_fixed'])]
    results=[]
    for name,module,args in jobs:
        start=time.perf_counter()
        with (OUT/f'{name}.log').open('w') as log:
            child=subprocess.Popen([sys.executable,'-u','-m',module,*args],stdout=log,stderr=subprocess.STDOUT)
            event(stage='fixed_storage_check',name=name,pid=child.pid);code=child.wait()
        row=dict(name=name,exit_code=code,seconds=time.perf_counter()-start)
        results.append(row);atomic(OUT/'fixed_checks.json',dict(rows=results));event(stage='fixed_storage_check_finished',**row)
        if code and name in ('gpu_state3','growth','trace_recovery2'):break


if __name__=='__main__':main()
