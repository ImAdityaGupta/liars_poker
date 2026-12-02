"""Final targeted checks and raw-child transport sweep after full-tree timing."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def main():
    while True:
        p=OUT/'speed_validation.json'
        if p.exists():
            rows=json.loads(p.read_text())['rows']
            if any(r['exit_code'] for r in rows):raise RuntimeError('Speed validation failed')
            if rows and rows[-1]['name']=='speed_full_fast_v2':break
        time.sleep(5)
    tasks=[('fast_recovery_latest',['scripts.check_pbs_fixed_growth_recovery','--raw-children','--fast']),
           ('selection_exact',['scripts.check_pbs_selection_speed'])]
    for limit in (1048576,4194304,16777216,1073741824):
        tasks.append((f'raw_child_limit{limit}',['scripts.profile_pbs_grown_batches','--tag','full69_growth_stress_v1',
            '--split-growth','16','--raw-children','--bulk-support','--parent-fence','--fast-storage','--raw-limit',str(limit)]))
    rows=[]
    for name,cmd in tasks:
        event(stage='speed_final_check_started',name=name)
        with (OUT/f'{name}.log').open('wb') as log:
            r=subprocess.run([sys.executable,'-u','-m',*cmd],stdout=log,stderr=subprocess.STDOUT)
        rows.append(dict(name=name,exit_code=r.returncode));atomic(OUT/'speed_final_checks.json',dict(rows=rows))
        event(stage='speed_final_check_finished',name=name,exit_code=r.returncode)
        if r.returncode:raise RuntimeError(f'{name} failed')


if __name__=='__main__':main()
