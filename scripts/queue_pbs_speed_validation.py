"""Run only after isolated probes; gate full-size execution on exact checks."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def main():
    while True:
        p=OUT/'speed_probe_queue.json'
        if p.exists():
            rows=json.loads(p.read_text())['rows']
            if any(r['exit_code'] for r in rows):raise RuntimeError('Initial speed probes failed')
            if rows and rows[-1]['name']=='grown_bulk1_parentfence1':break
        time.sleep(5)
    tasks=[('shared_storage_exact',['scripts.check_pbs_speed_storage']),
           ('fast_recovery_exact',['scripts.check_pbs_fixed_growth_recovery','--raw-children','--fast']),
           ('readonly_real',['scripts.check_pbs_readonly_speed','--second','20','--batch','1']),
           ('readonly_small',['scripts.check_pbs_readonly_speed','--second','56','--batch','16'])]
    for leaf in (16384,32768,65536,131072):
        tasks.append((f'leaf{leaf}',['scripts.benchmark_pbs_stream_prefetch','--second','20','--batch','5',
            '--parts','6','--prefetch-only','--split12','--reuse-output','--share-quant','--leaf-rows',str(leaf)]))
    tasks.append(('memory_full',['scripts.check_pbs_full_recovery_memory','--fast']))
    for fast in (False,True):
        tag='speed_full_fast_v2' if fast else 'speed_full_reference_v2'
        cmd=['scripts.run_pbs_uniform_six','--tag',tag,'--extra-edges','0','--growth-stages','0',
             '--updates','5','--target-nodes','1200000','--max-batch','64','--profile-update','5']
        if fast:cmd+=['--fast-storage','--fast-children','--fast-readonly']
        tasks.append((tag,cmd))
    rows=[]
    for name,cmd in tasks:
        event(stage='speed_validation_started',name=name)
        with (OUT/f'{name}.log').open('wb') as log:
            r=subprocess.run([sys.executable,'-u','-m',*cmd],stdout=log,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=r.returncode))
        atomic(OUT/'speed_validation.json',dict(rows=rows,current=name))
        event(stage='speed_validation_finished',name=name,exit_code=r.returncode)
        if r.returncode:raise RuntimeError(f'{name} failed; production remains paused')


if __name__=='__main__':main()
