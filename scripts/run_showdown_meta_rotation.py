"""Exclusive GPU scheduling for 2v5 meta work, optionally rotating with 4v4."""
import argparse
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import read_json,write_json


def main():
    p=argparse.ArgumentParser();p.add_argument('--neural',type=Path,required=True)
    p.add_argument('--meta',type=Path,required=True);p.add_argument('--minutes',type=float,default=60)
    p.add_argument('--meta-only',action='store_true',help='Leave 4v4 parked, including on completion or error')
    a=p.parse_args();meta=a.meta.resolve();neural=a.neural.resolve()
    stopped=[False]
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stopped.__setitem__(0,True))
    with (meta/'rotation_owner.lock').open('a') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        state=read_json(meta/'rotation.json');phase='meta' if a.meta_only else state.get('next','meta')
        while not stopped[0] and not (meta/'PAUSE_ROTATION').exists():
            if a.meta_only and read_json(meta/'status.json').get('stage')=='complete':
                write_json(meta/'rotation.json',dict(stage='complete',allocation='meta',meta_only=True,updated_unix=time.time()))
                return
            if phase=='meta' and read_json(meta/'status.json').get('stage')=='complete':phase='4v4'
            path=meta if phase=='meta' else neural
            lock=None
            if phase=='meta':
                # Same neural owner lock: no stale queue can concurrently own GPU.
                lock=(neural/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            (path/'PAUSE').unlink(missing_ok=True)
            command=([sys.executable,'-u','scripts/run_showdown_four_meta.py','--root',str(meta),'--minutes',str(a.minutes)]
                if phase=='meta' else [sys.executable,'-u','scripts/run_showdown_rotation.py','--root',str(neural),
                                      '--visit-minutes',str(a.minutes),'--one-visit'])
            write_json(meta/'rotation.json',dict(stage='running',allocation=phase,next=phase,started_unix=time.time(),minutes=a.minutes,meta_only=a.meta_only))
            with (meta/'rotation.log').open('a',buffering=1) as log:
                child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    if stopped[0] or (meta/'PAUSE_ROTATION').exists():(path/'PAUSE').touch()
                    time.sleep(3)
            if lock:lock.close()
            if child.returncode:
                write_json(meta/'rotation_error.json',dict(allocation=phase,returncode=child.returncode,time=time.time()))
                if a.meta_only:
                    write_json(meta/'rotation.json',dict(stage='error',allocation='meta',meta_only=True,updated_unix=time.time(),returncode=child.returncode))
                    return
                # A meta error must not idle or stop the independent 4v4 work.
                if phase=='meta':
                    (meta/'META_FAILED').touch()
                else:raise RuntimeError('4v4 queue failed; see its logs')
            if stopped[0] or (meta/'PAUSE_ROTATION').exists():break
            if a.meta_only and read_json(meta/'status.json').get('stage') in ('disk_space_required','memory_budget_required'):
                write_json(meta/'rotation.json',dict(stage='resource_limit',allocation='meta',meta_only=True,updated_unix=time.time()))
                return
            phase='meta' if a.meta_only else ('4v4' if phase=='meta' or (meta/'META_FAILED').exists() else 'meta')
            write_json(meta/'rotation.json',dict(stage='switching',next=phase,meta_only=a.meta_only,updated_unix=time.time()))
        write_json(meta/'rotation.json',dict(stage='paused',next=phase,meta_only=a.meta_only,updated_unix=time.time()))


if __name__=='__main__':main()
