"""Launch five unchanged-recipe continuation-game learning cycles."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB / 'matrix_cycles_repeat'


def main():
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    worker = OUT / 'worker.json'
    if worker.exists():
        prior = json.loads(worker.read_text())
        cmdline = Path(f'/proc/{prior["pid"]}/cmdline')
        if cmdline.exists() and b'matrix_cycles_repeat' in cmdline.read_bytes():
            print(json.dumps(dict(already_running=True, **prior)))
            return
        raise RuntimeError('Previous launch exists; inspect its saved progress before restarting')
    assert (LAB / 'matrix_cycles_mixed_large/checkpoint.pt').exists()
    free = shutil.disk_usage(LAB).free / 2**30
    if free < 1.5:
        raise RuntimeError(f'Only {free:.2f} GiB free; no worker launched')
    args = [sys.executable, '-u', 'scripts/run_pbs_sog_matrix_cycles.py',
            '--tag', 'matrix_cycles_repeat',
            '--from-checkpoint', 'matrix_cycles_mixed_large/checkpoint.pt',
            '--cycles', '5', '--games', '12', '--labels', '4096',
            '--fit-steps', '4000', '--teacher-updates', '128',
            '--teacher-gap', '0.01', '--teacher-max-updates', '256',
            '--d1-games', '128', '--batch', '64', '--mixed-span', '8']
    source_names = ['run_pbs_sog_matrix_cycles.py', 'pbs_sog.py',
                    'pbs_sog_matrix_value.py', 'pbs_sog_explicit_choice.py',
                    'pbs_sog_fast_choice.py', 'pbs_sog_batched_teachers.py',
                    'pbs_sog_stable_d1.py']
    with (OUT / 'worker.log').open('a') as stream:
        process = subprocess.Popen(args, cwd=ROOT, stdout=stream, stderr=stream,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
    receipt = dict(pid=process.pid, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                   tag=OUT.name, first_learning_cycle=4, final_learning_cycle=8,
                   command=args, disk_free_gib=free,
                   source_sha256={name: hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                                  for name in source_names})
    worker.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
