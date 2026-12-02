"""Run the indexed allocator checks and finish the full 10M-edge gate."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('pool_index','scripts.check_pbs_pool_index',[]),
          ('pinned_pool','scripts.check_pbs_pinned_pool',[]),
          ('frozen_game','scripts.check_pbs_six_frozen_game',[]),
          ('fixed_growth_recovery','scripts.check_pbs_fixed_growth_recovery',[]),
          ('full69_growth_resume','scripts.run_pbs_uniform_six',['--extra-edges','10000000','--growth-stages','2',
              '--selection-updates','4','--updates','8','--tag','full69_growth_stress_v1',
              '--target-nodes','1200000','--max-batch','64','--resume','--profile-update','6']),
          ('full_size_materialization','scripts.check_pbs_six_materialization',[]),
          ('grown_batch_profile','scripts.profile_pbs_grown_batches',[])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='final_gate',check=name)
        with (OUT/f'{name}_final_gate.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'final_gate_checks.json',dict(rows=rows))
        if code:
            event(stage='final_gate_failed',check=name,exit_code=code);sys.exit(code)
    event(stage='final_gate_complete')
