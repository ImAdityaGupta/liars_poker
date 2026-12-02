"""Finite transport comparison and full-size pinned-state capacity gate."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event

if __name__=='__main__':
    rows=[];jobs=[]
    for mode in ('staged','pinned'):
        jobs.extend([(f'state_{mode}','scripts.check_pbs_gpu_state',['--host-mode',mode]),
                     (f'profile_{mode}','scripts.profile_pbs_stream_cycle',['--host-mode',mode])])
    jobs.append(('full_pinned','scripts.probe_pbs_streaming_opening',
                 ['--claims','69','--updates','4','--precision','fixed12','--algorithm','ANS','--host-mode','pinned','--tag','full69_pinned_v1']))
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='transfer_check',check=name)
        with (OUT/f'{name}.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'transfer_checks.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='transfer_checks_complete')
