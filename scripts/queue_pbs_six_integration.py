"""Finite integration gates for grown policy recovery, export and selection."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event

if __name__=='__main__':
    rows=[]
    jobs=[('gpu_state4','scripts.check_pbs_gpu_state',[]),
          ('streaming4','scripts.check_pbs_streaming_opening',[]),
          ('growth_replay','scripts.check_pbs_stream_overlay',['--replay']),
          ('paged_growth','scripts.check_pbs_paged_policy',['--growth']),
          ('selection','scripts.check_pbs_stream_selection',[])]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='integration_check',check=name)
        with (OUT/f'{name}.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'integration_checks.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='integration_checks_complete',checks=len(rows))
