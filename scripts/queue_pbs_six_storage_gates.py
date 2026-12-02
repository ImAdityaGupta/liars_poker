"""Validate final byte-preserving storage optimizations and longer state size."""
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    jobs=[('run_lock','scripts.check_pbs_run_lock',[]),
          ('trace_storage','scripts.check_pbs_trace_storage',[]),
          ('child_batching','scripts.check_pbs_child_batching',[]),
          ('raw_storage','scripts.check_pbs_raw_children',[]),
          ('raw_growth_recovery','scripts.check_pbs_fixed_growth_recovery',['--raw-children']),
          ('cached_selection','scripts.check_pbs_current_selection',[]),
          ('full_size_materialization','scripts.check_pbs_six_materialization',[]),
          ('raw_batch_profile','scripts.profile_pbs_grown_batches',['--raw-children']),
          ('sixteen_stage_profile','scripts.profile_pbs_grown_batches',['--raw-children','--split-growth','16']),
          ('nvcomp_export','scripts.probe_pbs_nvcomp_export',[]),
          ('state_horizon','scripts.probe_pbs_state_horizon',[])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='storage_gate',check=name)
        with (OUT/f'{name}_storage_gate.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'storage_gate_checks.json',dict(rows=rows))
        if code:
            event(stage='storage_gate_failed',check=name,exit_code=code);sys.exit(code)
    event(stage='storage_gates_complete')
