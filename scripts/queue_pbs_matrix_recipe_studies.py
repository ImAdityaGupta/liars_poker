"""Wait for a saved boundary, apply the checked bundle, run finite studies."""
import argparse
import hashlib
import json
import os
import signal
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_recipe_screen_20261122'


def atomic(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def running(pid,needle):
    try:
        proc=Path(f'/proc/{pid}')
        return needle.encode() in (proc/'cmdline').read_bytes() and (proc/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except OSError:return False


def run(a):
    OUT.mkdir(exist_ok=True)
    state=dict(stage='waiting',pid=os.getpid(),old_pid=a.old_pid,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(OUT/'queue.json',state)
    while running(a.old_pid,'run_pbs_sog_matrix_cycles.py'):time.sleep(10)
    old=LAB/'matrix_cycles_repeat'
    assert json.loads((old/'status.json').read_text())['stage']=='complete'
    assert (old/'checkpoint.pt').exists()
    assert any(json.loads(s).get('round')==16 for s in (old/'evaluations.jsonl').read_text().splitlines())
    bundle=ROOT/a.bundle
    assert hashlib.sha256(bundle.read_bytes()).hexdigest()==a.sha256
    before=OUT/'source_before';before.mkdir(exist_ok=True)
    with tarfile.open(bundle,'r:gz') as tar:
        for item in tar.getmembers():
            assert item.isfile() and item.name.startswith('scripts/') and '..' not in Path(item.name).parts
            dest=(ROOT/item.name).resolve();assert ROOT in dest.parents
            if dest.exists():(before/dest.name).write_bytes(dest.read_bytes())
        tar.extractall(ROOT,filter='data')
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:cmd=(proc/'cmdline').read_bytes()
        except OSError:continue
        if b'monitor_pbs_sog_matrix.py' in cmd and b'--launch' not in cmd:
            os.kill(int(proc.name),signal.SIGTERM)
    time.sleep(1)
    subprocess.run([sys.executable,'scripts/monitor_pbs_sog_matrix.py','--launch'],cwd=ROOT,check=True)
    def child(args,label):
        command=[sys.executable,'-u','scripts/run_pbs_sog_recipe_study.py',*args]
        state.update(stage='running',label=label,command=command,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        with (OUT/f'{label}.log').open('a') as f:
            p=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            state['child_pid']=p.pid;atomic(OUT/'queue.json',state);code=p.wait()
        if code:raise RuntimeError(f'{label} failed ({code}); saved progress retained')
    atomic(LAB/'dashboard_active.json',dict(run='matrix_cycles_repeat',phase='studies'))
    child(['--mode','gates','--name','gates'],'gates')
    child(['--mode','targets','--name','targets','--batch','16'],'targets')
    child(['--mode','score','--name','base17','--games','32'],'base17')
    child(['--mode','score','--name','early16k','--early-edges','16384','--games','32'],'early16k')
    child(['--mode','score','--name','mean4','--mix-previous','3','--games','32'],'mean4')
    state.update(stage='complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));atomic(OUT/'queue.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old-pid',type=int,required=True)
    p.add_argument('--bundle',required=True);p.add_argument('--sha256',required=True);p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(exist_ok=True)
    if a.launch:
        receipt=OUT/'queue.json'
        if receipt.exists():
            prior=json.loads(receipt.read_text())
            if running(prior.get('pid',0),'queue_pbs_matrix_recipe_studies.py'):
                print(json.dumps(prior));sys.exit(0)
        with (OUT/'queue.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],cwd=ROOT,
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid,waiting_for=a.old_pid)))
    else:
        try:run(a)
        except Exception:
            atomic(OUT/'queue.json',dict(stage='failed',pid=os.getpid(),error=traceback.format_exc()));raise
