"""Finish full-size optimized continuation after the current storage gates."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    while True:
        path=OUT/'storage_gate_checks.json'
        if path.exists():
            rows=json.loads(path.read_text()).get('rows',[])
            if any(r['exit_code'] for r in rows):raise RuntimeError('Storage gate failed; no follow-up launched')
            if rows and rows[-1]['name']=='state_horizon':break
        time.sleep(5)
    jobs=[('recovery_memory','scripts.check_pbs_full_recovery_memory',[]),
        ('resident_child_parity','scripts.check_pbs_child_batching',[]),
        ('deferred_copy_recovery','scripts.check_pbs_fixed_growth_recovery',['--raw-children']),
        ('full69_optimized_resume','scripts.run_pbs_uniform_six',[
        '--tag','full69_growth_stress_v1','--extra-edges','10000000','--growth-stages','2',
        '--selection-updates','4','--updates','8','--target-final-updates','12',
        '--target-nodes','1200000','--max-batch','64','--resume','--raw-children']),
        ('both_seat_handoffs','scripts.check_pbs_six_materialization',['--update','20'])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='ready_gate',check=name)
        with (OUT/f'{name}_ready_gate.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'ready_gate_checks.json',dict(rows=rows))
        if code:event(stage='ready_gate_failed',check=name,exit_code=code);sys.exit(code)
    event(stage='ready_gates_complete')
