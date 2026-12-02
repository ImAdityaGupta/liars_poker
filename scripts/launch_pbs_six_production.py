"""Launch the validated large solve from a verified immutable source snapshot."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.pbs_six_common import ROOT,OUT,atomic,sha
from scripts.preserve_pbs_six_runtime import runtime


def main(a):
    required={
        'storage_gate_checks':['run_lock','trace_storage','child_batching','raw_storage',
            'raw_growth_recovery','cached_selection','full_size_materialization',
            'raw_batch_profile','sixteen_stage_profile','state_horizon'],
        'ready_gate_checks':['recovery_memory','resident_child_parity','deferred_copy_recovery','full69_optimized_resume','both_seat_handoffs'],
        'shape_gate_checks':['bounded_graph_parity','bounded_graph_recovery','actual_hand_padding','bucketed_throughput','unbucketed_throughput']}
    while True:
        incomplete=[]
        for filename,names in required.items():
            path=OUT/f'{filename}.json'
            rows=json.loads(path.read_text())['rows'] if path.exists() else []
            by_name={r['name']:r for r in rows}
            for name in names:
                if name not in by_name:incomplete.append(f'{filename}/{name}')
                elif by_name[name]['exit_code']!=0:raise RuntimeError(f'Failed gate: {filename}/{name}')
        if not incomplete:break
        if not a.wait:raise RuntimeError('Incomplete gates: '+', '.join(incomplete))
        time.sleep(5)
    if shutil.disk_usage(OUT).free<10*2**30:raise RuntimeError('Production requires 10 GiB current disk headroom')
    policy_check=OUT/'padded_played_policy.json'
    if not policy_check.exists():
        subprocess.check_call([sys.executable,'-u','-m','scripts.check_pbs_padded_policy'],cwd=ROOT)
    if not policy_check.exists() or not json.loads(policy_check.read_text()).get('passed'):
        raise RuntimeError('Padded played-policy/conditional-value gate has not passed')
    folder=OUT/a.tag
    if folder.exists():raise ValueError('Refuse to overwrite or duplicate an existing production run')
    source=OUT/'full69_growth_stress_v1'
    env=json.loads((source/'environment.json').read_text())
    if sha(source/'environment.pt')!=env['sha256']:raise ValueError('Frozen game changed')
    runtime(a.tag)
    frozen=OUT/'runtimes'/a.tag
    manifest=json.loads((frozen/'source_manifest.json').read_text())
    folder.mkdir()
    os.link(source/'environment.pt',folder/'environment.pt')
    shutil.copyfile(source/'environment.json',folder/'environment.json')
    args=[sys.executable,'-u','-m','scripts.run_pbs_uniform_six','--tag',a.tag,
        '--extra-edges','10000000','--growth-stages','16','--selection-updates','16',
        '--updates',str(a.updates),'--target-nodes','1200000','--max-batch','64','--raw-children']
    log=folder/'worker.log'
    with log.open('ab',buffering=0) as output:
        child=subprocess.Popen(args,cwd=frozen,stdin=subprocess.DEVNULL,stdout=output,
                               stderr=subprocess.STDOUT,start_new_session=True)
    receipt=dict(pid=child.pid,command=args,cwd=str(frozen),log=str(log),
        source_sha256=manifest['source_sha256'],matrix_sha256=env['matrix_sha256'],
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        note='Multi-day target; early played-policy publications at 256/512/1024/2048/4096 final updates. No strength evaluation is implied.')
    atomic(folder/'launch.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='production_uniform6_10m_v1')
    p.add_argument('--updates',type=int,default=8192);p.add_argument('--wait',action='store_true');main(p.parse_args())
