"""Narrow deployment bundle; retains the VM's existing trainer and checkpoints."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT=Path(__file__).resolve().parents[1]
SCRIPTS=['run_showdown_rotation.py','run_showdown_publication_loop.py',
 'monitor_showdown_rotation.py','check_showdown_hybrid.py','tune_showdown_allocation.py',
 'benchmark_showdown_checkpoint_batches.py','sweep_showdown_inference.py',
 'start_showdown_four_hybrids.py']
TESTS=['test_hybrid_prefix.py','test_showdown_rotation.py','test_showdown_monitor.py',
 'test_showdown_fit_schedule.py']

if __name__=='__main__':
    output=ROOT/'artifacts/showdown_four_hybrid_setup';output.mkdir(parents=True,exist_ok=True)
    paths=[ROOT/'scripts'/s for s in SCRIPTS]+[ROOT/'tests'/s for s in TESTS]
    paths += [ROOT/'configs/neural_cfr_plus'/f'showdown_rank6_{name}-hybrid.json'
              for name in ('2v4','4v2','3v3','3v4','4v3')]
    archive=output/'source.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for path in paths:tar.add(path,arcname=path.relative_to(ROOT))
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    (output/'manifest.json').write_text(json.dumps(dict(sha256=digest,files=[str(p.relative_to(ROOT)) for p in paths]),indent=2))
    print(json.dumps(dict(bytes=archive.stat().st_size,sha256=digest)))
