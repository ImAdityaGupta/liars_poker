"""Validate bounded resident child replay after the current full-size gate."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    while True:
        path=OUT/'ready_gate_checks.json'
        if path.exists():
            rows=json.loads(path.read_text()).get('rows',[])
            if any(r['exit_code'] for r in rows):raise RuntimeError('Ready gate failed; follow-up not launched')
            if rows and rows[-1]['name']=='both_seat_handoffs':break
        time.sleep(5)
    jobs=[('resident_child_parity','scripts.check_pbs_child_batching',[]),
          ('resident_recovery','scripts.check_pbs_fixed_growth_recovery',['--raw-children']),
          ('resident_full_size_export','scripts.check_pbs_six_materialization',['--update','20','--rebuild'])]
    rows=[]
    for name,module,args in jobs:
        start=time.perf_counter();event(stage='replay_gate',check=name)
        with (OUT/f'{name}_replay_gate.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'replay_gate_checks.json',dict(rows=rows))
        if code:event(stage='replay_gate_failed',check=name,exit_code=code);sys.exit(code)
    event(stage='replay_gates_complete')
