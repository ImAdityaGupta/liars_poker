"""Reconstruct rho07, then extend its unchanged-menu CFR solve; do not resume the meta loop."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE=Path('/root/liars_poker')
ROOT=Path('artifacts/cfr69_rho07_extended_20261028')
ORIGINAL=Path('artifacts/cfr69_rho_meta_20261026')

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));os.replace(tmp,path)

def main():
    os.chdir(BASE);ROOT.mkdir(exist_ok=True)
    with (ORIGINAL/'runner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        old=json.loads((ORIGINAL/'status.json').read_text())
        assert old['status']=='paused',old
        config=json.loads((ORIGINAL/'solve_rho07/config.json').read_text())
        evaluation=dict(b_policy='artifacts/cfr69_opening_rollout_bench_20261020/base_policy',
            j_policy='artifacts/cfr69_opening_rollout_bench_20261020/j_policy',
            m02='artifacts/cfr69_nested_meta_20261021/solve_m02/snapshot_01000',
            latest_m='artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000',
            games=65536,batch=4096,seed=202610287)
        for key in ('b_policy','j_policy','m02','latest_m'):
            assert Path(evaluation[key]).is_dir(),evaluation[key]
        write(ROOT/'evaluation_config.json',evaluation)
        status=dict(status='running',stage='cfr',meta=7,pid=os.getpid(),started=time.time(),
            progress=str(ROOT/'solve_rho07/progress.json'),menu_options=len(config['menu']),
            error=None,note='Reconstruct 0–2000 with original seed/schedule, then 12 microbatches through 5000. Original rho paused.')
        write(ROOT/'status.json',status)
        cmd=[sys.executable,'scripts/run_cfr69_r_solve.py','--root',str(ROOT),'--meta','7',
            '--blueprint',config['blueprint'],'--menu-manifest',config['menu_manifest'],
            '--series-tag','rho','--updates','5000','--batch','32768','--snapshot-every','500',
            '--extension-after','2000','--extension-microbatches','12',
            '--tune-extension-batches',
            '--evaluation-config',str(ROOT/'evaluation_config.json'),
            '--compare-snapshot',str(ORIGINAL/'solve_rho07/snapshot_02000')]
        write(ROOT/'launch.json',dict(command=cmd,original_config=config,evaluation=evaluation))
        try:
            subprocess.run(cmd,check=True)
            status.update(status='complete',updated=time.time())
        except BaseException as error:
            status.update(status='failed',error=str(error),updated=time.time())
            raise
        finally:
            write(ROOT/'status.json',status)

if __name__=='__main__':main()
