"""Start the approved fixed uniform-six+10M solve using validated recovery."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,ROOT,atomic,sha
from scripts.pbs_fixed_topology import load_topology
from scripts.preserve_pbs_six_runtime import runtime


def main(a):
    for path in (OUT/'checkpoint_cycle_full_v2/cycle_passed.json',OUT/'direct_checkpoint_gate.json',OUT/'fixed_production_gate.json'):
        if not json.loads(path.read_text())['passed']:raise RuntimeError(f'Failed gate: {path}')
    if shutil.disk_usage(OUT).free<300*2**30:raise RuntimeError('Need 300 GiB free before production launch')
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:data=proc.read_bytes()
        except (FileNotFoundError,PermissionError,ProcessLookupError):continue
        if b'scripts.run_pbs_uniform_six' in data:raise RuntimeError('A solver is already running')
    folder=OUT/a.tag
    if folder.exists():raise ValueError('Refuse to overwrite existing production folder')
    source=OUT/'benchmark_full10m_topology'
    items,signature,identity=load_topology(source)
    env=json.loads((source/'environment.json').read_text())
    if sha(source/'environment.pt')!=env['sha256']:raise ValueError('Frozen environment failed verification')
    folder.mkdir();topology=folder/'fixed_topology';topology.mkdir()
    manifest=json.loads((source/'trace.json').read_text())
    shutil.copyfile(source/'trace.json',topology/'trace.json')
    for entry in manifest.get('growth',[]):
        if 'file' in entry:shutil.copyfile(source/entry['file'],topology/entry['file'])
    assert load_topology(topology)[1]==signature
    os.link((source/'environment.pt').resolve(),folder/'environment.pt')
    shutil.copyfile(source/'environment.json',folder/'environment.json')
    runtime(a.tag);frozen=OUT/'runtimes'/a.tag
    code=json.loads((frozen/'source_manifest.json').read_text())
    command=[sys.executable,'-u','-m','scripts.run_pbs_uniform_six','--tag',a.tag,'--fixed-topology',str(topology),
             '--extra-edges','10000000','--growth-stages','0','--updates',str(a.updates),
             '--target-nodes','1200000','--max-batch','64','--host-gib','170','--pool-gib','192',
             '--raw-children','--raw-child-limit',str(2**30),'--fast-storage','--fast-children','--fast-readonly',
             '--fast-paths','--child-pages','--resident-averages','--fused-pack','--fast-cf','--global-children',
             '--stable-children','--merge-children','--fast-calls','--checkpoint-seconds','3000','--checkpoint-recovery','rollback']
    environment=dict(os.environ,LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu')
    log=folder/'worker.log'
    with log.open('ab',buffering=0) as handle:
        worker=subprocess.Popen(command,cwd=frozen,env=environment,stdin=subprocess.DEVNULL,stdout=handle,
                                stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=worker.pid,command=command,cwd=str(frozen),log=str(log),source_sha256=code['source_sha256'],
                matrix_sha256=env['matrix_sha256'],topology_sha256=signature,selected_nodes=len(items),
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                note='Fresh CFR+ regrets and averages on saved uniform-six + 10M topology; no edge-selection stages.')
    atomic(folder/'launch.json',record);print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='production_uniform6_fixed10m_20261130')
    p.add_argument('--updates',type=int,default=8192);main(p.parse_args())
