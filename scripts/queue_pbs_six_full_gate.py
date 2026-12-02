"""Restart/export gates followed by the actual full-six plus 10M stress run."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('single_prefetch','scripts.check_pbs_state_prefetch',[]),
          ('single_prefetch_large','scripts.benchmark_pbs_stream_prefetch',['--second','8','--batch','2','--parts','4']),
          ('full69_growth_stress','scripts.run_pbs_uniform_six',['--extra-edges','10000000','--growth-stages','2',
              '--selection-updates','4','--updates','8','--tag','full69_growth_stress_v1',
              '--target-nodes','1200000','--max-batch','64','--resume'])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='full_engineering_gate',check=name)
        with (OUT/f'{name}_v3.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'full_gate_checks_v3.json',dict(rows=rows))
        if code:sys.exit(code)
    event(stage='full_engineering_gate_complete')
