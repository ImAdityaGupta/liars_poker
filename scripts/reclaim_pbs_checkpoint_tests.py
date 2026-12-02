"""Remove only the two explicitly approved disposable full-size test images."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    root = Path('/root/liars_poker/artifacts/pbs_uniform_six_20261129').resolve()
    tags = ('checkpoint_cycle_full_v1', 'checkpoint_cycle_full_v2')
    for tag in ('checkpoint_cycle_small_v2', 'checkpoint_cycle_full_v2'):
        assert json.loads((root / tag / 'cycle_passed.json').read_text())['passed']
    assert json.loads((root / 'direct_checkpoint_gate.json').read_text())['passed']
    assert json.loads((root / 'checkpoint_cycle_queue.json').read_text())['stage'] == 'complete'
    with Path('/root/checkpoint-cycle-results.tar.gz').open('rb') as handle:
        assert hashlib.file_digest(handle, 'sha256').hexdigest() == '309f379e43cb0eb656325995e93307cf83c7872690455ced9c4289f7bba8c324'
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            command = proc.read_bytes()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if any(module in command for module in (b'scripts.check_pbs_checkpoint_cycle', b'scripts.run_pbs_uniform_six')):
            raise RuntimeError('Solver/test still running; refusing cleanup')
    paths = []
    for tag in tags:
        candidate = root / tag / 'restart'
        if candidate.is_symlink() or candidate.resolve() != candidate:
            raise ValueError('Unexpected checkpoint path')
        if candidate.exists():
            paths.append(candidate)
    before = shutil.disk_usage(root).free
    sizes = {str(path): sum(p.stat().st_size for p in path.rglob('*') if p.is_file()) for path in paths}
    if args.apply:
        for path in paths:
            shutil.rmtree(path)
    result = dict(applied=args.apply, deleted_bytes=sizes, free_before=before,
                  free_after=shutil.disk_usage(root).free,
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  retained='All test logs, reference comparisons, small tests and verified results archive')
    if args.apply:
        (root / 'checkpoint_test_cleanup.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
