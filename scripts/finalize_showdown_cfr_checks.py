"""Run final checks sequentially on the paused VM; leave resume to the agent."""
from pathlib import Path
import subprocess,sys
root=Path('/root/liars_poker');log=root/'artifacts/showdown_2v5_meta_20261031/final_cfr_checks_20261101.log'
with log.open('a',buffering=1) as out:
    for script in ('validate_showdown_parallel_update.py','benchmark_showdown_gpu_diagnostic.py','migrate_showdown_meta_checkpoint.py'):
        out.write('START '+script+'\n')
        subprocess.run([sys.executable,'-u','scripts/'+script],cwd=root,stdout=out,stderr=subprocess.STDOUT,check=True)
        out.write('DONE '+script+'\n')
