"""Serial numerical gates then matched full-size tuning, bounded to benchmarks."""
from pathlib import Path
import json
import re
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def active():
    wanted={'scripts.benchmark_pbs_h100','scripts.benchmark_pbs_h100_compute','scripts.queue_pbs_h100_compute'}
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=path.read_bytes().decode().split('\0')
        except (OSError,UnicodeDecodeError):continue
        if '-m' in args and args[args.index('-m')+1] in wanted:return True
    return False


def main():
    deadline=time.monotonic()+5400
    while active():
        if time.monotonic()>deadline:raise TimeoutError('Earlier benchmark still active')
        time.sleep(10)
    compute=OUT/'h100_compute_v1';transport=OUT/'h100_transport_v1'
    for folder in (compute,transport):
        if not json.loads((folder/'complete.json').read_text())['passed']:raise RuntimeError(f'Failed benchmark: {folder}')
    results=json.loads((compute/'parent.json').read_text())
    best=min((r for r in results if r['batch']==2),key=lambda r:r['seconds'])
    subprocess.run([sys.executable,'-u','-m','scripts.check_pbs_h100_residency','--children'],check=True)
    subprocess.run([sys.executable,'-u','-m','scripts.check_pbs_h100_compute','--config',json.dumps(best['config'])],check=True)
    timings=json.loads((transport/'timings.json').read_text());medians={}
    import statistics
    for row in timings:
        if row['label'].startswith('async'):medians.setdefault(row['label'],[]).append(row['seconds'])
    label=min(medians,key=lambda s:statistics.median(medians[s]))
    slots,norm,decode=map(int,re.fullmatch(r'async(\d+)_norm(\d)_decode(\d)',label).groups())
    specs=[dict(kind='fast_global_roots',enabled=True),dict(kind='measure',label='fast_child_roots',updates=3),
        dict(kind='child_resident',gib=24),dict(kind='measure',label='resident_children',updates=3),
        dict(kind='kernel',config=best['config'],leaf_rows=best['leaf_rows']),dict(kind='measure',label='best_parent_kernel',updates=3),
        dict(kind='transport',slots=slots,normalize=bool(norm),predecode=bool(decode)),dict(kind='measure',label='best_transport',updates=3),
        dict(kind='kernel',config=None,leaf_rows=16384),dict(kind='measure',label='kernel_control',updates=3),
        dict(kind='kernel',config=best['config'],leaf_rows=best['leaf_rows']),dict(kind='measure',label='kernel_repeat',updates=3),
        dict(kind='parent_resident',mode='compressed',gib=20),dict(kind='measure',label='resident_parents20',updates=3),
        dict(kind='stop')]
    tag='h100_full_tuned_v1';folder=OUT/tag
    event(stage='h100_final_start',parent=best,transport=label,tag=tag)
    with Path('/root/h100_full_tuned.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-u','-m','scripts.benchmark_pbs_h100','--tag',tag,
            '--target-nodes','1200000','--pool-gib','192','--profile-init','--control'],stdout=log,stderr=subprocess.STDOUT)
        while not (folder/'ready.json').exists():
            if child.poll() is not None:raise RuntimeError(f'Full benchmark failed during setup: {child.returncode}')
            time.sleep(10)
        for i,spec in enumerate(specs):atomic(folder/'requests'/f'{i:03d}.json',spec)
        if child.wait()!=0:raise RuntimeError('Full benchmark failed; inspect retained log/results')
    event(stage='h100_final_complete',tag=tag)


if __name__=='__main__':main()
