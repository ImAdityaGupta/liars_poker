"""Final policy-average transport check after the independent async sweep."""
import json
import argparse
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic
from scripts.queue_pbs_speed_async_probe import child


def main(reuse_checks=False):
    while True:
        path=OUT/'async_speed_decision.json'
        if path.exists():
            decision=json.loads(path.read_text())
            if decision.get('complete'):break
        time.sleep(5)
    use_async=decision['worthwhile'] and json.loads((OUT/'speed_full_async_comparison.json').read_text())['runs'][1]['median_last3']<json.loads((OUT/'speed_full_comparison.json').read_text())['runs'][1]['median_last3']*.98
    flags=['--async-d2h'] if use_async else []
    if reuse_checks:
        for name in ('selection_speed_nonzero','pinned_average_parity','pinned_growth_recovery'):
            assert json.loads((OUT/f'{name}.json').read_text())['passed'],name
    else:
        child('selection_nonzero',['scripts.check_pbs_selection_speed','--uniform'])
        child('pinned_average_exact',['scripts.check_pbs_early_average','--pinned'])
        child('pinned_recovery_exact',['scripts.check_pbs_fixed_growth_recovery','--raw-children','--fast','--pinned-averages',*flags])
    tag='speed_full_pinned_sync_v2' if not use_async else 'speed_full_pinned_async_v2'
    child(tag,['scripts.run_pbs_uniform_six','--tag',tag,
        '--extra-edges','0','--growth-stages','0','--updates','5','--target-nodes','1200000','--max-batch','64',
        '--fast-storage','--fast-children','--fast-readonly','--pinned-averages','--profile-update','5',*flags])
    child('compare_full_pinned',['scripts.compare_pbs_speed_full','--candidate',tag])
    result=json.loads((OUT/'speed_full_pinned_comparison.json').read_text())
    base=json.loads((OUT/('speed_full_async_comparison.json' if use_async else 'speed_full_comparison.json')).read_text())
    atomic(OUT/'pinned_speed_decision.json',dict(complete=True,passed=True,async_d2h=use_async,
        control=base['runs'][1]['median_last3'],candidate=result['runs'][1]['median_last3'],
        worthwhile=result['runs'][1]['median_last3']<base['runs'][1]['median_last3']*.99))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--reuse-checks',action='store_true');p.add_argument('--background',action='store_true');a=p.parse_args()
    if a.background:
        args=[sys.executable,'-u','-m','scripts.queue_pbs_speed_pinned_probe']
        if a.reuse_checks:args.append('--reuse-checks')
        with (OUT/'pinned_probe_queue.log').open('ab',buffering=0) as log:
            process=subprocess.Popen(args,cwd=OUT.parents[1],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=process.pid)))
    else:main(a.reuse_checks)
