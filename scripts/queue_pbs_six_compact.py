"""Bounded pinned compaction, 32-bit indexing, then recover the full probe."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event

if __name__=='__main__':
    jobs=[('pool','scripts.check_pbs_pinned_pool',[]),
          ('stream_i32','scripts.check_pbs_streaming_opening',[]),
          ('growth_i32','scripts.check_pbs_stream_overlay',['--replay']),
          ('full_compact','scripts.probe_pbs_streaming_opening',['--claims','69','--updates','4','--precision','fixed12',
            '--algorithm','ANS','--host-mode','slab','--host-gib','140','--tag','full69_slab_v1','--resume']),
          ('page_size','scripts.probe_pbs_page_size',[])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='compaction_check',check=name)
        with (OUT/f'{name}.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'compact_checks.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='compact_checks_complete')
