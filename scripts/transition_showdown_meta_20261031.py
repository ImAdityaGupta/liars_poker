"""Apply only the authorized cadence change or freeze the 2v5 baseline."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/root/liars_poker')

def read(p): return json.loads(p.read_text())

def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''): h.update(block)
    return h.hexdigest()

def cadence():
    q=ROOT/'artifacts/showdown_rank6_hybrid45_20261031'
    with (q/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert read(q/'rotation.json')['stage']=='paused' and (q/'PAUSE').exists()
        for name in ('5v4-hybrid','4v5-hybrid'):
            save(q/name/'publication_interval.json',dict(iterations=1000,
                reason='User requested O4 + evaluation every 1000 updates; finish pending publication first'))
        assert subprocess.run(['tmux','has-session','-t','=showdown_hybrid45'],capture_output=True).returncode!=0
        (q/'PAUSE').unlink()
    cmd=f'{sys.executable} -u scripts/run_showdown_rotation.py --root {q} --visit-minutes 60 >>{q}/rotation.log 2>&1'
    subprocess.run(['tmux','new-session','-d','-s','showdown_hybrid45',cmd],cwd=ROOT,check=True)
    print('Cadence requests installed; queue resumed preserving pending publication and visit budget.')

def freeze():
    q=ROOT/'artifacts/showdown_rank6_rotation_20261028';run=q/'2v5-hybrid'
    out=ROOT/'artifacts/showdown_2v5_meta_20261031'
    if (out/'frozen.json').exists():
        manifest=read(out/'frozen.json')
        for name,h in manifest['hashes'].items(): assert digest(out/'baseline'/name)==h
    else:
        scores=[]
        for p in (run/'sampled_evaluation').glob('*/summary.json'):
            s=read(p)
            if s.get('games_per_seat',0)>=1048576 and (run/'snapshots'/p.parent.name/'READY.json').exists():
                scores.append((s['iteration'],p,s))
        iteration,p,score=max(scores,key=lambda x:x[0])
        snapshot=run/'snapshots'/p.parent.name
        assert read(snapshot/'average_policy/metadata.json')['spec']['hand_size']==2
        target=out/'baseline';target.mkdir(parents=True,exist_ok=True)
        hashes={}
        for source in (snapshot/'average_policy').iterdir():
            if source.is_file():
                dest=target/source.name;shutil.copy2(source,dest)
                hashes[source.name]=digest(source)
                assert digest(dest)==hashes[source.name]
        assert 'hybrid_prefix.pt' in hashes
        save(out/'baseline_evaluation.json',score)
        save(out/'source_manifest.json',read(run/'manifest.json'))
        manifest=dict(source=str(snapshot),iteration=iteration,policy=str(target),hashes=hashes,
            created_unix=time.time(),menu=['frozen_opposite_seat','D1(current_target)','exact_call'],
            note='Two seat-specific loops; shared frozen self-play values. Asymmetric implementation requires validation.')
        save(out/'frozen.json',manifest)
    config=read(q/'active_allocations.json')
    if '2v5-hybrid' in config['allocations']:
        save(out/'queue_before.json',config)
        config['allocations']=[n for n in config['allocations'] if n!='2v5-hybrid']
        assert config['allocations']
        config.setdefault('dispositions',{})['2v5-hybrid']='Parked for continuation-menu refinement; frozen baseline '+str(manifest['iteration'])
        save(q/'active_allocations.json',config)
    (run/'PAUSE').touch()
    save(out/'status.json',dict(stage='baseline_frozen',updated_unix=time.time(),meta_started=False))
    print(json.dumps(manifest),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['cadence','freeze']);a=p.parse_args()
    cadence() if a.action=='cadence' else freeze()
