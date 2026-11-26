"""Bounded efficiency sweep, then a longer fixed-PBS convergence curve."""
import subprocess
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from scripts.control_pbs_range_iterative import OUT, atomic, identity, utc


if __name__ == '__main__':
    atomic(OUT/'job.json', dict(identity=identity(__import__('os').getpid()), utc=utc()))
    configurations = [(8, 1, 32), (8, 4, 16), (8, 4, 64), (8, 16, 32), (8, 32, 32),
                      (48, 4, 32), (48, 16, 32), (48, 32, 32)]
    for start, batch, tile in configurations:
        with (OUT/f'sweep_s{start}_b{batch}_t{tile}.log').open('w') as f:
            cmd = [sys.executable, '-u', str(ROOT/'scripts/benchmark_pbs_range_iterative.py'),
                   '--start', str(start), '--batch', str(batch), '--tile', str(tile), '--quick', '--budgets', '128']
            q = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=f, timeout=180)
        if q.returncode:
            print((OUT/f'sweep_s{start}_b{batch}_t{tile}.log').read_text()[-2000:], flush=True)
        else:
            print((OUT/f'probe_s{start}_b{batch}_t{tile}.json').read_text(), flush=True)
