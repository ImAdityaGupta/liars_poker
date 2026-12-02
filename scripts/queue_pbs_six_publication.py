"""Finite selection, storage and real-driver integration checks."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('pool_trim','scripts.check_pbs_pinned_pool',[]),
          ('current_selection','scripts.check_pbs_current_selection',[]),
          ('driver_smoke','scripts.run_pbs_uniform_six',['--claims','18','--extra-edges','10000','--growth-stages','3',
             '--selection-updates','4','--updates','32','--tag','driver_smoke_v1','--target-nodes','1200','--max-batch','4','--resume']),
          ('policy_storage_16','scripts.benchmark_pbs_policy_storage',['--second','16']),
          ('policy_storage_32','scripts.benchmark_pbs_policy_storage',['--second','32'])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='publication_check',check=name)
        with (OUT/f'{name}_v2.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'publication_checks_v2.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='publication_checks_complete')
