"""CPU-only SIGKILL/TerminateProcess gate for atomic restart publication.

Uses the production image writer with synthetic compressed bytes. The GPU
save/load continuation gate tests numerical state separately.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import torch
from scripts.pbs_direct_checkpoint import DirectCheckpoint,digest


IDENTITY={'test':'direct_checkpoint_crash_v1'}


def write(folder,iteration,killable=False):
    folder=Path(folder);cp=DirectCheckpoint(folder,identity=IDENTITY)
    payload=torch.arange(1024*1024,dtype=torch.int32).view(torch.uint8)
    frame=SimpleNamespace(payload=payload,scale=None,numel=payload.numel(),
                          shape=tuple(payload.shape),precision='fixed12',raw12=True,split12=False)
    cp.pending={0:threading.Event()}
    if killable:
        original=cp._write_tensor
        def interrupted(f,z):
            original(f,z);f.flush()
            (folder/'kill_ready').write_text('partial payload exists, LATEST not changed')
            time.sleep(60)
            raise AssertionError('Parent should kill this process')
        cp._write_tensor=interrupted
    cp._write([(0,{'reg0':frame})],dict(iteration=iteration),None,{})
    if cp.error:raise cp.error
    return cp


def kill_write(folder,iteration):
    process=subprocess.Popen([sys.executable,'-m','scripts.check_pbs_checkpoint_crash',
                              '--worker',str(folder),'--iteration',str(iteration)])
    try:
        deadline=time.monotonic()+30
        while not (folder/'kill_ready').exists():
            if process.poll() is not None:raise RuntimeError('Kill worker exited before partial write')
            if time.monotonic()>deadline:raise TimeoutError('Kill worker did not start')
            time.sleep(.05)
        process.kill();process.wait(timeout=10)
        assert process.returncode!=0
    finally:
        if process.poll() is None:process.kill();process.wait()


def main():
    root=Path(tempfile.mkdtemp(prefix='pbs_checkpoint_crash_'))
    first=root/'no_complete_image';first.mkdir()
    kill_write(first,1)
    assert not (first/'LATEST.json').exists()
    cp=DirectCheckpoint(first,identity=IDENTITY);cp.clean_incomplete()
    assert not list(first.glob('update_*'))
    folder=root/'with_complete_image';cp=write(folder,10)
    original=(folder/'LATEST.json').read_bytes()
    path,metadata=cp.latest();payload_sha=digest(path/'frames.bin')
    kill_write(folder,11)
    assert (folder/'LATEST.json').read_bytes()==original
    fresh=DirectCheckpoint(folder,identity=IDENTITY)
    assert fresh.latest()[1]['iteration']==10
    assert digest(fresh.latest()[0]/'frames.bin')==payload_sha
    fresh.clean_incomplete()
    assert len(list(folder.glob('update_*')))==1
    write(folder,12);write(folder,13)
    assert len(list(folder.glob('update_*')))==2
    assert fresh.latest()[1]['iteration']==13
    print(json.dumps(dict(passed=True,root=str(root),checks=[
        'process_killed_mid_write','initial_orphan_cleanup','previous_manifest_unchanged',
        'previous_payload_unchanged','fresh_process_can_read','two_generation_retention'])))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker');p.add_argument('--iteration',type=int)
    a=p.parse_args()
    if a.worker:write(a.worker,a.iteration,killable=True)
    else:main()
