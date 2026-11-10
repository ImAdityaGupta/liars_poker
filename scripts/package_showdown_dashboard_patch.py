"""Prepare the two read-only dashboard modules and their regression checks."""
from pathlib import Path
import hashlib
import sys
import tarfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.monitor_showdown_rotation import page

if __name__=='__main__':
    output=ROOT/'artifacts/showdown_dashboard_cache';output.mkdir(parents=True,exist_ok=True)
    (output/'dashboard.html').write_text(page(['2v3-hybrid','2v4-hybrid','4v2-hybrid','3v3-hybrid'],60),encoding='utf-8')
    archive=output/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for name in ['liars_poker/eval/neural_run_monitor.py','scripts/monitor_showdown_rotation.py','tests/test_showdown_monitor.py']:
            tar.add(ROOT/name,arcname=name)
    print(hashlib.sha256(archive.read_bytes()).hexdigest(),archive.stat().st_size)
