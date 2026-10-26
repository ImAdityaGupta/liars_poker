"""Remove only the approved old LP continuation columns; retain policies/logs."""
from pathlib import Path
import json
import os
import signal
import time


def main():
    run = Path('/root/liars_poker/artifacts/cfr69_guarded_lp_from_p22_20261021')
    target = run / 'roots'
    if target.is_symlink() or target.resolve() != target or not target.is_dir():
        raise RuntimeError('Unexpected cache target')
    # This is the stopped LP process group inspected immediately before cleanup.
    proc = Path('/proc/698200/cmdline')
    if proc.exists():
        cmd = proc.read_bytes().replace(b'\0', b' ').decode()
        if 'scripts/run_cfr69_guarded_first_response.py' not in cmd or os.getpgid(698200) != 698198:
            raise RuntimeError('Old LP process identity changed')
        os.killpg(698198, signal.SIGKILL)
        time.sleep(0.3)
    files = sorted(target.glob('c*_r*/column_*.npy'))
    rows = []
    for path in files:
        if path.is_symlink() or target not in path.resolve().parents:
            raise RuntimeError(f'Unexpected cache path: {path}')
        stat = path.stat()
        rows.append({'path': str(path.relative_to(run)), 'bytes': stat.st_size,
                     'links': stat.st_nlink})
    manifest = {'removed_files': rows, 'logical_bytes': sum(r['bytes'] for r in rows),
                'retained': 'policy_P*.npy, per-root diagnostics, run summaries and logs',
                'reason': 'User approved removing guarded LP root cache on 2026-10-24'}
    (run / 'removed_continuation_cache.json').write_text(json.dumps(manifest, indent=2))
    for path in files:
        path.unlink()
    print(json.dumps({'removed_files': len(rows), 'logical_gib': manifest['logical_bytes'] / 2**30,
                      'remaining_columns': len(list(target.glob('c*_r*/column_*.npy'))),
                      'retained_policies': len(list(target.glob('c*_r*/policy_P*.npy')))}))


if __name__ == '__main__':
    main()
