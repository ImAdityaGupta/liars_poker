"""Bound long-run graph shapes and then launch the validated production solve."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


if __name__=='__main__':
    while True:
        path=OUT/'ready_gate_checks.json';rows=json.loads(path.read_text()).get('rows',[]) if path.exists() else []
        if any(r['exit_code'] for r in rows):raise RuntimeError('Prior ready gate failed')
        if rows and rows[-1]['name']=='both_seat_handoffs':break
        time.sleep(5)
    jobs=[('bounded_graph_parity','scripts.check_pbs_child_batching',[]),
        ('bounded_graph_recovery','scripts.check_pbs_fixed_growth_recovery',['--raw-children']),
        ('actual_hand_padding','scripts.check_pbs_padded_replay',[]),
        ('bucketed_throughput','scripts.profile_pbs_grown_batches',['--raw-children','--split-growth','16']),
        ('unbucketed_throughput','scripts.profile_pbs_grown_batches',['--raw-children','--split-growth','16','--no-pad-children'])]
    rows=[]
    for name,module,args in jobs:
        event(stage='shape_gate',check=name);start=time.perf_counter()
        with (OUT/f'{name}_shape_gate.log').open('w') as f:
            code=subprocess.call([sys.executable,'-u','-m',module,*args],stdout=f,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=code,seconds=time.perf_counter()-start))
        atomic(OUT/'shape_gate_checks.json',dict(rows=rows))
        if code:raise SystemExit(code)
    event(stage='shape_gates_complete')
    subprocess.check_call([sys.executable,'-u','-m','scripts.launch_pbs_six_production'])
