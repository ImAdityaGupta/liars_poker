"""Final storage, replay, read-only selection and full-size publication gates."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('archive','scripts.check_pbs_six_archive',[]),
          ('early_average','scripts.check_pbs_early_average',[]),
          ('fixed_growth_recovery','scripts.check_pbs_fixed_growth_recovery',[]),
          ('trace_publication','scripts.check_pbs_paged_policy',['--growth','--trace']),
          ('grown_workspace','scripts.probe_pbs_grown_workspace',[]),
          ('full69_growth_resume','scripts.run_pbs_uniform_six',['--extra-edges','10000000','--growth-stages','2',
              '--selection-updates','4','--updates','8','--tag','full69_growth_stress_v1',
              '--target-nodes','1200000','--max-batch','64','--resume']),
          ('full_size_materialization','scripts.check_pbs_six_materialization',[])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='production_check',check=name)
        with (OUT/f'{name}_production_v2.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'production_checks_v2.json',dict(rows=rows))
        if code:
            event(stage='production_check_failed',check=name,exit_code=code);sys.exit(code)
    event(stage='production_checks_complete')
