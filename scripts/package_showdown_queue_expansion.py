"""Small explicit code/config overlay; never includes experiment artifacts."""
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
paths=['scripts/'+n for n in ('showdown_gap_stop.py','run_showdown_publication_loop.py',
       'run_showdown_rotation.py','monitor_showdown_rotation.py','deploy_showdown_queue_expansion.py')]
paths += ['configs/neural_cfr_plus/showdown_rank6_'+name+'.json' for name in ('3v5-hybrid','5v3-hybrid')]
paths += ['tests/'+n for n in ('test_showdown_gap_stop.py','test_showdown_rotation.py',
          'test_showdown_budget_retuning.py','test_showdown_monitor.py')]
out=ROOT/'artifacts/showdown_queue_expansion_20261030';out.mkdir(parents=True,exist_ok=True)
with tarfile.open(out/'source.tar.gz','w:gz') as tar:
    for name in paths:tar.add(ROOT/name,arcname=name)
print(out/'source.tar.gz')
