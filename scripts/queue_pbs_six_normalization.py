"""Validate bucketed normalization, then measure full-size bounded slabs."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event

if __name__=='__main__':
    jobs=[('normalization','scripts.benchmark_pbs_normalization',[]),
          ('stream_bucket','scripts.check_pbs_streaming_opening',[]),
          ('growth_bucket','scripts.check_pbs_stream_overlay',['--replay']),
          ('profile_slab','scripts.profile_pbs_stream_cycle',['--host-mode','slab']),
          ('full_slab','scripts.probe_pbs_streaming_opening',['--claims','69','--updates','4','--precision','fixed12',
            '--algorithm','ANS','--host-mode','slab','--host-gib','140','--tag','full69_slab_v1'])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='normalization_check',check=name)
        with (OUT/f'{name}.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'normalization_checks.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='normalization_checks_complete')
