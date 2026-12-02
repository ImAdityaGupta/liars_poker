"""Deploy the validated execution pipeline at the preserved production boundary."""
import json
from pathlib import Path
import shutil
import subprocess
import time
from scripts.pbs_six_common import OUT,atomic,sha
from scripts.preserve_pbs_six_runtime import runtime


def main():
    decision=json.loads((OUT/'pipeline_speed_decision.json').read_text())
    if not decision.get('passed'):raise RuntimeError('Missing final pipeline validation')
    for name in decision['gates']:
        if not json.loads((OUT/name).read_text()).get('passed'):raise RuntimeError(f'Failed gate: {name}')
    folder=OUT/'production_uniform6_10m_v1'
    receipt=json.loads((folder/'launch.json').read_text())
    process=Path(f"/proc/{receipt['pid']}/cmdline")
    if process.exists() and process.read_bytes():raise RuntimeError('Previous production writer is alive')
    status=json.loads((folder/'status.json').read_text());trace=json.loads((folder/'trace.json').read_text())
    if status.get('stage')!='paused_at_committed_update' or len(trace['records'])!=182 or len(trace.get('growth',[]))!=11:
        raise RuntimeError('Expected preserved update182 /11growth stages; review changed boundary')
    if shutil.disk_usage(OUT).free<8*2**30:raise RuntimeError('Less than8GiB disk headroom')
    devices=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True)
    active=[]
    for line in devices.splitlines():
        if line.strip().isdigit():
            pid=int(line.strip());p=Path(f'/proc/{pid}/cmdline')
            if p.exists() and p.read_bytes():active.append(pid)
    if active:raise RuntimeError(f'Another GPU workload is active: {active}')
    version='production_uniform6_10m_speed_v3';frozen=OUT/'runtimes'/version
    if frozen.exists():raise RuntimeError('New frozen runtime already exists; inspect previous deployment')
    old=dict(receipt);trace_hash=sha(folder/'trace.json')
    atomic(folder/'launch_before_speed_v3.json',old);runtime(version)
    manifest=json.loads((frozen/'source_manifest.json').read_text())
    args=list(old['command'])
    for flag in decision['flags']:
        if flag not in args:args.append(flag)
    if '--resume' not in args:args.append('--resume')
    transition=dict(committed_updates=182,growth_stages=11,trace_sha256=trace_hash,
        old_runtime=old['cwd'],new_runtime=str(frozen),source_sha256=manifest['source_sha256'],
        flags=decision['flags'],benchmark=decision['benchmark'],
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        note='Preserved game, tree, CFR schedule, quantization and averaging. Only validated execution/storage changes.')
    atomic(folder/'speed_transition_v3.json',transition)
    (folder/'STOP').unlink(missing_ok=True)
    with Path(old['log']).open('ab',buffering=0) as log:
        child=subprocess.Popen(args,cwd=frozen,stdin=subprocess.DEVNULL,stdout=log,
                               stderr=subprocess.STDOUT,start_new_session=True)
    receipt.update(pid=child.pid,command=args,cwd=str(frozen),source_sha256=manifest['source_sha256'],resumed_utc=transition['utc'])
    atomic(folder/'launch.json',receipt);atomic(OUT/'pipeline_deployed.json',dict(**transition,pid=child.pid))
    print(json.dumps(dict(pid=child.pid,runtime=str(frozen),committed_updates=182,flags=decision['flags'])),flush=True)

if __name__=='__main__':main()
