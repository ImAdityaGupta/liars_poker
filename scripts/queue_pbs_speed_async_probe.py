"""Test copy/compute overlap; require a measured gain before a full-size test."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,event


def child(name,args):
    event(stage='async_speed_probe',name=name)
    with (OUT/f'{name}.log').open('wb') as log:
        r=subprocess.run([sys.executable,'-u','-m',*args],stdout=log,stderr=subprocess.STDOUT)
    if r.returncode:raise RuntimeError(f'{name} failed: inspect its log')


def main():
    while True:
        p=OUT/'speed_final_checks.json'
        if p.exists():
            rows=json.loads(p.read_text())['rows']
            if any(r['exit_code'] for r in rows):raise RuntimeError('Final validation failed')
            if rows and rows[-1]['name']=='raw_child_limit1073741824':break
        time.sleep(5)
    child('compare_full_speed',['scripts.compare_pbs_speed_full'])
    child('async_parity',['scripts.check_pbs_fixed_growth_recovery','--raw-children','--fast','--async-d2h'])
    common=['scripts.benchmark_pbs_stream_prefetch','--second','20','--batch','5','--parts','6',
            '--prefetch-only','--split12','--reuse-output','--share-quant']
    child('async_cycle_control',common)
    child('async_cycle_candidate',common+['--async-d2h'])
    old=json.loads((OUT/'prefetch_benchmark_20_5_16384_split_reuse_shared.json').read_text())['median_seconds']['True']
    new=json.loads((OUT/'prefetch_benchmark_20_5_16384_split_reuse_shared_async.json').read_text())['median_seconds']['True']
    worthwhile=new<old*.97
    atomic(OUT/'async_speed_decision.json',dict(control=old,candidate=new,worthwhile=worthwhile,full_test_complete=False))
    if worthwhile:
        child('speed_full_async_v2',['scripts.run_pbs_uniform_six','--tag','speed_full_async_v2',
            '--extra-edges','0','--growth-stages','0','--updates','5','--target-nodes','1200000','--max-batch','64',
            '--fast-storage','--fast-children','--fast-readonly','--async-d2h','--profile-update','5'])
        child('compare_full_async',['scripts.compare_pbs_speed_full','--candidate','speed_full_async_v2'])
    atomic(OUT/'async_speed_decision.json',dict(control=old,candidate=new,worthwhile=worthwhile,full_test_complete=worthwhile,complete=True))


if __name__=='__main__':main()
