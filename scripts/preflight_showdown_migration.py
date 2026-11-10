"""Check new five-card hybrids on the destination before starting its queue."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker')
QUEUE=ROOT/'artifacts/showdown_rank6_rotation_20261028'
OUT=ROOT/'artifacts/showdown_migration_checks_20261030'

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    def run(args):
        subprocess.run([sys.executable,*args],cwd=ROOT,check=True)
    run(['-m','pytest','tests/test_hybrid_prefix.py','tests/test_showdown_rotation.py',
         'tests/test_showdown_monitor.py','tests/test_showdown_fit_schedule.py'])
    for game in ('2v5-hybrid','5v2-hybrid'):
        config=f'configs/neural_cfr_plus/showdown_rank6_{game}.json'
        run(['-u','scripts/check_showdown_hybrid.py','--config',config,'--name',game,
             '--output',str(QUEUE/('smoke_'+game))])
        run(['-u','scripts/tune_showdown_allocation.py','--config',config,
             '--output',str(QUEUE/('tuning_'+game))])
    (OUT/'passed.json').write_text(json.dumps(dict(completed_unix=time.time())))
