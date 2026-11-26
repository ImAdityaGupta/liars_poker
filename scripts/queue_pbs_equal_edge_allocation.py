"""Validate, construct and score one adaptive challenger; never rebuild C2."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_equal_edges import OUT,main as control,read
from scripts.control_pbs_leaf_study import atomic,identity,same,utc


def run(a):
    import fcntl
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    control(False)
    me=identity(os.getpid())
    def publish(stage,**kw):atomic(OUT/'queue.json',dict(stage=stage,owner=me,utc=utc(),**kw))
    def child(label,command):
        if shutil.disk_usage(ROOT).free<12*2**30:raise RuntimeError('Need 12 GiB free; prior scores preserved')
        with (OUT/(label+'.log')).open('a') as f:
            p=subprocess.Popen(command,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            time.sleep(.05);publish('running',job=label,child=identity(p.pid))
            code=p.wait()
        if code:raise RuntimeError(f'{label} failed, exit {code}; progress retained')
    try:
        child('validation',[sys.executable,'-m','pytest','tests/test_pbs_deviation_allocation.py',
                           'tests/test_pbs_five_search.py','-q','-p','no:cacheprovider'])
        atomic(OUT/'validation.json',dict(passed=True,utc=utc(),suite='existing 24 allocation/commitment checks'))
        child('full_size_smoke',[sys.executable,'-u','scripts/run_pbs_equal_edge_allocation.py','--mode','smoke'])
        assert read(OUT/'equal_edge_smoke.json')['passed']
        child('build_and_evaluate',[sys.executable,'-u','scripts/run_pbs_equal_edge_allocation.py','--games',str(a.games)])
        # Verify that using C2 as a reference did not change its saved opening.
        import hashlib
        reference=read(OUT/'reference_c2.json')
        assert hashlib.sha256(Path(reference['source']).read_bytes()).hexdigest()==reference['opening_manifest_sha256']
        publish('complete',games_per_seat=a.games,c2_unchanged=True)
    finally:
        control(True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    parser.add_argument('--games',type=int,default=192)
    a=parser.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        prior=read(OUT/'queue.json')
        if prior.get('owner') and same(prior['owner']):raise RuntimeError('Equal-edge owner already running')
        with (OUT/'owner.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--games',str(a.games)],
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        time.sleep(.5);assert p.poll() is None
        print(json.dumps(identity(p.pid)))
    else:
        try:run(a)
        except Exception:
            atomic(OUT/'queue.json',dict(stage='failed',owner=identity(os.getpid()),utc=utc(),error=traceback.format_exc()))
            raise
