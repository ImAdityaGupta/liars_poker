"""Request a checkpoint-boundary stop, retaining the original resume command."""
import json
import os
import argparse
from pathlib import Path
import signal
import subprocess
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.control_pbs_leaf_study import identity,atomic,utc

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_blocks_20261123'


def request():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'ownership.json').exists():
        print((OUT/'ownership.json').read_text());return
    found=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:r=identity(int(path.name))
        except OSError:continue
        if 'scripts/run_pbs_sog_matrix_cycles.py' in r['command']:found.append(r)
    assert len(found)==1,found
    worker=found[0];cmd=worker['command'];tag=cmd[cmd.index('--tag')+1]
    marker=LAB/tag/'STOP_AFTER_CYCLE'
    assert not marker.exists(),'Existing stop belongs to another task'
    checkpoint=LAB/tag/'checkpoint.pt'
    receipt=dict(utc=utc(),learner=worker,tag=tag,marker=str(marker),
        checkpoint_mtime=checkpoint.stat().st_mtime,stage='waiting_for_checkpoint',resumed=False,
        dashboard=json.loads((LAB/'dashboard_active.json').read_text()))
    atomic(OUT/'ownership.json',receipt)
    marker.write_text('Owned by matrix_blocks_20261123; checkpoint, evaluate, then pause.\n')
    atomic(OUT/'status.json',dict(stage='implementation',utc=utc(),
        description='Preparing CALL/M block resolver; learner finishes its checkpoint first.'))
    print(json.dumps(receipt))


def publish():
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:r=identity(int(path.name))
        except OSError:continue
        if any(c.endswith('/monitor_pbs_sog_matrix.py') or c=='scripts/monitor_pbs_sog_matrix.py' for c in r['command']):
            if '--launch' not in r['command'] and r['state']!='Z':os.kill(r['pid'],signal.SIGTERM)
    time.sleep(.5)
    subprocess.run([sys.executable,'scripts/monitor_pbs_sog_matrix.py','--launch'],cwd=ROOT,check=True)


def status():
    owner=json.loads((OUT/'ownership.json').read_text())
    from scripts.control_pbs_leaf_study import same
    result=dict(learner_live=same(owner['learner']))
    for label,path in [('learner',LAB/owner['tag']/'status.json'),('queue',OUT/'queue.json'),('study',OUT/'status.json')]:
        result[label]=json.loads(path.read_text()) if path.exists() else None
    print(json.dumps(result,indent=2))


def start_preserved():
    queue=json.loads((OUT/'queue.json').read_text())
    assert queue['stage']=='waiting_for_checkpoint' and 'child' not in queue
    process=identity(queue['pid'])
    assert any(c.endswith('queue_pbs_matrix_blocks.py') for c in process['command'])
    os.kill(process['pid'],signal.SIGTERM)
    from scripts.control_pbs_leaf_study import same
    for _ in range(100):
        if not same(process):break
        time.sleep(.05)
    else:raise RuntimeError('Waiting supervisor did not exit')
    subprocess.run([sys.executable,'scripts/queue_pbs_matrix_blocks.py','--launch','--preserve-in-memory'],cwd=ROOT,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['request','publish','status','start-preserved'],nargs='?',default='request')
    a=p.parse_args();{'request':request,'publish':publish,'status':status,'start-preserved':start_preserved}[a.mode]()
