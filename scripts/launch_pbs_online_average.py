"""Migrate the protected production checkpoint into a frozen averaging runtime.

First invocation validates two production updates and pauses after saving.
The continue invocation uses that saved average window and leaves training on.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,ROOT,atomic,sha


PATCHES=['pbs_online_average.py','pbs_checkpoint_policy.py','pbs_direct_checkpoint.py',
         'pbs_streaming_opening.py','pbs_global_children.py','pbs_trace_policy.py','run_pbs_uniform_six.py']


def main(a):
    folder=OUT/'production_uniform6_fixed10m_20261130'
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=proc.read_bytes()
        except (OSError,PermissionError):continue
        if any(name in cmd for name in (b'-m\x00scripts.run_pbs_uniform_six',b'-m\x00scripts.benchmark_pbs_online_average',b'-m\x00scripts.check_pbs_online_average')):
            raise RuntimeError('A solver or validation worker is still running')
    gate=json.loads((OUT/'online_average_final_gate_20261130/results.json').read_text())
    if len(gate['results'])!=2 or any(r['exit_code'] for r in gate['results']):raise RuntimeError('Final gates have not passed')
    benchmark=OUT/'online_average_fused_full_20261130/timings.json'
    measured=json.loads(benchmark.read_text())
    if measured['source_update']!=2262 or len(measured['rows'])!=6 or not measured['rows'][-1]['averaged']:
        raise RuntimeError('Final whole-tree benchmark has not completed')
    pointer=json.loads((folder/'restart/LATEST.json').read_text())
    generation=folder/'restart'/pointer['generation']
    if sha(generation/'manifest.json')!=pointer['manifest_sha256']:raise ValueError('Source checkpoint manifest is corrupt')
    meta=json.loads((generation/'manifest.json').read_text())
    if sha(generation/'solver.pt')!=meta['solver_sha256']:raise ValueError('Source checkpoint state is corrupt')
    backup=folder/'launch_before_online_average.json'
    frozen=OUT/'runtimes'/('production_uniform6_online_average_20261130_v2' if a.retry_migration else 'production_uniform6_online_average_20261130')
    if a.continue_training:frozen=Path(json.loads((folder/'launch.json').read_text())['cwd'])
    if not a.continue_training:
        if meta['iteration']!=2262:raise ValueError('Migration source must be the protected update 2262')
        if frozen.exists() or (backup.exists() and not a.retry_migration):raise ValueError('Migration already prepared; inspect before repeating')
        original=json.loads((backup if a.retry_migration else folder/'launch.json').read_text());base=Path(original['cwd'])
        shutil.copytree(base,frozen,ignore=shutil.ignore_patterns('artifacts','__pycache__'))
        os.symlink(ROOT/'artifacts',frozen/'artifacts',target_is_directory=True)
        receipt={}
        for name in PATCHES:
            shutil.copyfile(ROOT/'scripts'/name,frozen/'scripts'/name)
            receipt[name]=sha(frozen/'scripts'/name)
        atomic(frozen/'averaging_patch.json',dict(base_runtime=str(base),files=receipt,
            source_checkpoint=pointer,average_start=2262,first_weight=1,
            final_benchmark=dict(path=str(benchmark),sha256=sha(benchmark)),
            recovery_gates=gate))
        if not a.retry_migration:atomic(backup,original)
    else:
        if meta['iteration']<2264 or not meta.get('policy',{}).get('complete'):raise ValueError('No verified complete migrated policy')
        if meta['policy']['average_start']!=2262:raise ValueError('Unexpected averaging window')
        verified=json.loads((folder/'averaging_migration_verified.json').read_text())
        if not verified['passed'] or verified['iteration']!=2264:raise ValueError('Full-sized migration has not been verified')
    receipt=json.loads((frozen/'averaging_patch.json').read_text())
    for name,digest in receipt['files'].items():
        if sha(frozen/'scripts'/name)!=digest:raise ValueError('Frozen averaging runtime changed')
    original=json.loads(backup.read_text());command=list(original['command'])
    command+=['--resume','--online-average','--average-chunk',str(a.chunk),'--average-gib','60']
    if not a.continue_training:command+=['--pause-after-update','2264']
    stop=folder/'STOP'
    if stop.exists():stop.rename(folder/f'STOP_before_average_resume_{time.time_ns()}')
    with (folder/'worker.log').open('ab',buffering=0) as log:
        worker=subprocess.Popen(command,cwd=frozen,env=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu'),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(original,pid=worker.pid,command=command,cwd=str(frozen),averaging_patch=receipt,
                base_source_sha256=original.get('source_sha256'),
                averaging_patch_sha256=sha(frozen/'averaging_patch.json'),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                note='Existing regrets retained; full linear averages begin after update 2262 with weight one.')
    atomic(folder/'launch.json',record)
    print(json.dumps(dict(stage='averaging_production_launched',pid=worker.pid,continue_training=a.continue_training,
                         source_update=meta['iteration'],average_start=2262,log=str(folder/'worker.log'))),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--continue-training',action='store_true');p.add_argument('--chunk',type=int,default=134217728)
    p.add_argument('--retry-migration',action='store_true')
    main(p.parse_args())
