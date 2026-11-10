"""Create a source-only bundle for the fresh 5v4/4v5 worker."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ['run_cfr_plus_69_sparse_adaptive.py', 'run_showdown_rotation.py',
 'run_showdown_publication_loop.py', 'showdown_fit_schedule.py', 'showdown_gap_stop.py',
 'check_showdown_hybrid.py', 'tune_showdown_allocation.py',
 'benchmark_showdown_checkpoint_batches.py', 'sweep_showdown_inference.py',
 'evaluate_showdown_publication.py', 'monitor_showdown_rotation.py',
 'benchmark_showdown_2v2.py', 'start_showdown_hybrid45.sh']
TESTS = ['test_showdown_rotation.py', 'test_showdown_gap_stop.py', 'test_hybrid_prefix.py']

if __name__ == '__main__':
    output = ROOT/'artifacts/showdown_hybrid45_setup'
    output.mkdir(parents=True, exist_ok=True)
    paths = list((ROOT/'liars_poker').rglob('*.py'))
    paths += [ROOT/'scripts'/s for s in SCRIPTS]
    paths += [ROOT/'tests'/s for s in TESTS]
    paths += list((ROOT/'configs/neural_cfr_plus').glob('showdown_rank6_*.json'))
    archive = output/'source.tar.gz'
    with tarfile.open(archive, 'w:gz') as tar:
        for path in sorted(paths):
            tar.add(path, arcname=path.relative_to(ROOT))
    result = dict(bytes=archive.stat().st_size, sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  files=[str(p.relative_to(ROOT)) for p in paths])
    (output/'manifest.json').write_text(json.dumps(result, indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='files'}))
