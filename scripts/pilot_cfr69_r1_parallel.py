"""Measure two independent R1 roots sequentially and concurrently."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def command(root: str, out: Path) -> list[str]:
    return [sys.executable, '-u', 'scripts/benchmark_cfr69_r1_batching.py',
            '--mode', 'precomputed', '--root', root, '--json-out', str(out)]


def result(stdout: str, stderr: str, code: int) -> dict:
    if code:
        raise RuntimeError(f'benchmark failed ({code}): {stderr[-2000:]}')
    return json.loads(stdout.strip().splitlines()[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path,
                    default=Path('artifacts/cfr69_r1_batching_pilot_20261021'))
    ap.add_argument('--roots', nargs='+', default=['10,11', '1,5'])
    ap.add_argument('--parallel-only', action='store_true')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    roots = args.roots
    reports = {}
    for mode in (('parallel',) if args.parallel_only else ('sequential', 'parallel')):
        started = time.perf_counter()
        if mode == 'sequential':
            children = []
            for root in roots:
                completed = subprocess.run(command(root, args.out / f'{mode}_{root.replace(",", "_")}.json'),
                                           text=True, capture_output=True)
                children.append(result(completed.stdout, completed.stderr,
                                       completed.returncode))
        else:
            processes = [subprocess.Popen(command(root, args.out / f'{mode}_{root.replace(",", "_")}.json'),
                                          text=True, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE)
                         for root in roots]
            children = []
            for process in processes:
                stdout, stderr = process.communicate()
                children.append(result(stdout, stderr, process.returncode))
        reports[mode] = {'wall_seconds': round(time.perf_counter() - started, 3),
                         'children': children}
        print(json.dumps({mode: reports[mode]}), flush=True)
    (args.out / f'parallel_pilot_{len(roots)}.json').write_text(
        json.dumps(reports, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
