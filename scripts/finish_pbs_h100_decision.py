"""Finish bounded decision tests and package evidence after the GPU worker exits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker-pid', type=int, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    proc = Path(f'/proc/{args.worker_pid}/cmdline')
    while proc.exists() and b'scripts.benchmark_pbs_h100' in proc.read_bytes():
        if time.monotonic() - started > 1800:
            raise TimeoutError('Final benchmark exceeded bounded wait; inspect worker')
        time.sleep(5)
    result = OUT / 'h100_full_tuned_v2' / 'complete.json'
    complete = result.exists() and json.loads(result.read_text()).get('passed', False)
    if complete:
        check = subprocess.run([sys.executable, '-u', '-m', 'scripts.check_pbs_h100_compute',
                                '--config', 'null', '--fast-calls'], check=False)
        print(json.dumps(dict(full_benchmark_passed=True, numerical_check_exit=check.returncode)), flush=True)
    else:
        print(json.dumps(dict(full_benchmark_passed=False, note='Retain failure logs')), flush=True)
    subprocess.run([sys.executable, '-m', 'scripts.pack_pbs_h100_results'], check=True)


if __name__ == '__main__':
    main()
