"""Resume the preserved production trace only after all speed gates pass."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,sha
from scripts.preserve_pbs_six_runtime import runtime


def read(name):return json.loads((OUT/name).read_text())


def main(wait=False):
    while not (OUT/'pinned_speed_decision.json').exists():
        if not wait:raise RuntimeError('Final average transport gate has not finished')
        for name in ('speed_validation.json','speed_final_checks.json'):
            p=OUT/name
            if p.exists() and any(r['exit_code'] for r in json.loads(p.read_text())['rows']):
                raise RuntimeError(f'Failed gate: {name}')
        time.sleep(5)
    decision=read('pinned_speed_decision.json')
    if not decision.get('complete') or not decision.get('passed'):raise RuntimeError('Final speed gate did not pass')
    for name in ('speed_full_comparison.json','fast_growth_recovery.json','selection_speed_exact.json',
                 'selection_speed_nonzero.json','pinned_average_parity.json','pinned_growth_recovery.json',
                 'speed_full_pinned_comparison.json'):
        if not read(name).get('passed'):raise RuntimeError(f'Failed correctness receipt: {name}')
    async_decision=read('async_speed_decision.json')
    if decision['async_d2h']:
        for name in ('async_growth_recovery.json','speed_full_async_comparison.json'):
            if not read(name).get('passed'):raise RuntimeError(f'Failed async correctness gate: {name}')
    # Microbenchmarks only decide which candidates to test. Deployment is
    # determined by complete-tree timings, including early policy averages.
    options=[dict(tag='fast',seconds=read('speed_full_comparison.json')['runs'][1]['median_last3'],async_d2h=False,pinned_averages=False)]
    if async_decision.get('full_test_complete'):
        options.append(dict(tag='async',seconds=read('speed_full_async_comparison.json')['runs'][1]['median_last3'],async_d2h=True,pinned_averages=False))
    options.append(dict(tag='pinned',seconds=read('speed_full_pinned_comparison.json')['runs'][1]['median_last3'],
                        async_d2h=decision['async_d2h'],pinned_averages=True))
    chosen=min(options,key=lambda r:r['seconds'])
    if chosen['seconds']>=options[0]['seconds']*.98:chosen=options[0]
    rows=[]
    for p in OUT.glob('grown_batch_profile_raw_stages16_bucketed_bulk_parentfence_faststorage*.json'):
        row=json.loads(p.read_text());rows.append(row)
    by_limit={r['raw_limit']:r for r in rows}
    if set(by_limit)!={1048576,4194304,16777216,1073741824}:raise RuntimeError('Incomplete child storage sweep')
    baseline=by_limit[1048576];best=min(rows,key=lambda r:r['seconds'])
    limit=best['raw_limit'] if best['seconds']<baseline['seconds']*.97 else 1048576
    tag='production_uniform6_10m_v1';folder=OUT/tag
    receipt=json.loads((folder/'launch.json').read_text())
    process=Path(f"/proc/{receipt['pid']}/cmdline")
    if process.exists() and process.read_bytes():raise RuntimeError('Previous production process is still alive')
    status=json.loads((folder/'status.json').read_text());trace=json.loads((folder/'trace.json').read_text())
    if status.get('stage')!='paused_at_committed_update' or len(trace['records'])!=160 or len(trace.get('growth',[]))!=9:
        raise RuntimeError('Preserved production boundary changed; review before deployment')
    if shutil.disk_usage(OUT).free<8*2**30:raise RuntimeError('Insufficient disk headroom for resumed trace')
    devices=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    active=[]
    for line in devices.splitlines():
        if line.strip().isdigit():
            pid=int(line.strip());p=Path(f'/proc/{pid}/cmdline')
            if p.exists() and p.read_bytes():active.append(pid)
    if active:raise RuntimeError(f'Another GPU job remains active: {active}')
    version='production_uniform6_10m_speed_v2'
    frozen=OUT/'runtimes'/version
    if frozen.exists():raise RuntimeError('Speed runtime already exists; review existing launch instead of duplicating')
    old=dict(receipt);atomic(folder/'launch_before_speed_v2.json',old)
    trace_hash=sha(folder/'trace.json');runtime(version)
    manifest=json.loads((frozen/'source_manifest.json').read_text())
    args=list(old['command'])
    args+=['--resume','--fast-storage','--fast-children','--fast-readonly','--raw-child-limit',str(limit)]
    if chosen['async_d2h']:args.append('--async-d2h')
    if chosen['pinned_averages']:args.append('--pinned-averages')
    transition=dict(committed_updates=160,growth_stages=9,trace_sha256=trace_hash,
        old_runtime=old['cwd'],new_runtime=str(frozen),source_sha256=manifest['source_sha256'],
        raw_child_limit=limit,async_d2h=chosen['async_d2h'],pinned_averages=chosen['pinned_averages'],timing_choices=options,
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        note='Same game, schedule, partition layout, quantized integers, averaging and 160 committed updates. Only execution/storage changes.')
    atomic(folder/'speed_transition_v2.json',transition)
    (folder/'STOP').unlink(missing_ok=True)
    with Path(old['log']).open('ab',buffering=0) as log:
        child=subprocess.Popen(args,cwd=frozen,stdin=subprocess.DEVNULL,stdout=log,
            stderr=subprocess.STDOUT,start_new_session=True)
    receipt.update(pid=child.pid,command=args,cwd=str(frozen),source_sha256=manifest['source_sha256'],
                   resumed_utc=transition['utc'])
    atomic(folder/'launch.json',receipt)
    atomic(OUT/'speed_deployed.json',dict(**transition,pid=child.pid,command=args))
    print(json.dumps(dict(pid=child.pid,committed_updates=160,runtime=str(frozen),flags=args[args.index('--resume'):])) ,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');p.add_argument('--background',action='store_true')
    a=p.parse_args()
    if a.background:
        with (OUT/'speed_resume_gate.log').open('ab',buffering=0) as log:
            process=subprocess.Popen([sys.executable,'-u','-m','scripts.resume_pbs_six_speed','--wait'],
                cwd=OUT.parents[1],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(gated_resume_pid=process.pid)),flush=True)
    else:main(a.wait)
