"""Finish the live cycle, then resume with 48 games, optionally indefinitely."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/matrix_cycles_repeat'
STATE=OUT/'collection_transition.json'


def read(path):return json.loads(path.read_text())


def atomic(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def running(pid,needle):
    proc=Path(f'/proc/{pid}')
    try:
        command=(proc/'cmdline').read_bytes()
        return needle.encode() in command and (proc/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def launch(indefinite=False):
    prior=read(STATE) if STATE.exists() else {}
    if prior.get('state') in ('waiting_for_cycle','launched'):
        pid=prior.get('worker_pid',prior.get('pid'))
        if pid and running(pid,'pbs_') and prior.get('indefinite',False)==indefinite:
            print(json.dumps(prior));return
        assert indefinite and prior.get('state')=='launched' and running(pid,'run_pbs_sog_matrix_cycles.py'), 'Transition receipt already exists; inspect before retrying'
        atomic(OUT/'collection_transition_before_indefinite.json',prior)
    old=read(OUT/'worker.json');assert running(old['pid'],'run_pbs_sog_matrix_cycles.py')
    status=read(OUT/'status.json');assert status['stage'] not in ('failed','complete')
    atomic(STATE,dict(state='prepared',old_pid=old['pid'],games=48,indefinite=indefinite,
                     final_learning_cycle=None if indefinite else old['final_learning_cycle']))
    (OUT/'STOP_AFTER_CYCLE').write_text('Finish this cycle and its evaluation, then transition to 48 collection games.\n')
    with (OUT/'collection_transition.log').open('a') as stream:
        process=subprocess.Popen([sys.executable,'-u',__file__,'--run'],cwd=ROOT,
            stdout=stream,stderr=stream,stdin=subprocess.DEVNULL,start_new_session=True)
    print(json.dumps(dict(transition_pid=process.pid,old_worker=old['pid'],games=48,indefinite=indefinite)))


def run():
    state=read(STATE);state.update(state='waiting_for_cycle',pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(STATE,state)
    while running(state['old_pid'],'run_pbs_sog_matrix_cycles.py'):time.sleep(10)
    assert read(OUT/'status.json')['stage']=='complete','Previous worker did not complete normally'
    events=[json.loads(line) for line in (OUT/'events.jsonl').read_text().splitlines() if line.strip()]
    completed=[r['cycle'] for r in events if r['stage']=='cycle_complete']
    cycle=max(completed)
    assert any(r['stage']=='evaluation_complete' and r.get('round')==cycle and r.get('opponent')=='D1' for r in events)
    indefinite=state.get('indefinite',False)
    remaining=0 if indefinite else state['final_learning_cycle']-(cycle+1)
    if not indefinite and remaining<=0:
        state.update(state='complete',reason='Authorized final cycle already complete');atomic(STATE,state);return
    previous_worker=read(OUT/'worker.json');previous_recipe=read(OUT/'recipe.json')
    suffix='indefinite' if indefinite else 'games48'
    atomic(OUT/f'worker_before_{suffix}.json',previous_worker)
    atomic(OUT/f'recipe_before_{suffix}.json',previous_recipe)
    (OUT/'STOP_AFTER_CYCLE').rename(OUT/f'STOP_AFTER_CYCLE.applied_{suffix}')
    args=[sys.executable,'-u','scripts/run_pbs_sog_matrix_cycles.py','--tag',OUT.name,'--resume',
          '--cycles',str(remaining),'--games','48','--labels','4096','--fit-steps','4000',
          '--teacher-updates','128','--teacher-gap','0.01','--teacher-max-updates','256',
          '--d1-games','128','--batch','64','--mixed-span','8']
    assert (OUT/'checkpoint.pt').exists()
    with (OUT/'worker.log').open('a') as stream:
        process=subprocess.Popen(args,cwd=ROOT,stdout=stream,stderr=stream,stdin=subprocess.DEVNULL,start_new_session=True)
    receipt=dict(previous_worker,pid=process.pid,command=args,collection_games=48,indefinite=indefinite,
                 final_learning_cycle=state['final_learning_cycle'],disk_free_gib=shutil.disk_usage(OUT).free/2**30,
                 resumed_after_learning_cycle=cycle+1,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    receipt['source_sha256']={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                              for name in previous_worker['source_sha256']}
    atomic(OUT/'worker.json',receipt)
    state.update(state='launched',worker_pid=process.pid,first_learning_cycle=cycle+2,remaining_cycles=None if indefinite else remaining)
    atomic(STATE,state)
    time.sleep(15)
    assert running(process.pid,'run_pbs_sog_matrix_cycles.py'),'Resumed worker exited during startup'
    assert read(OUT/'recipe.json')['games']==48,'Resumed recipe did not activate'
    assert read(OUT/'recipe.json')['cycles']==remaining,'Resumed cycle limit did not activate'
    state['startup_verified']=True;atomic(STATE,state);print(json.dumps(state),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',action='store_true')
    parser.add_argument('--indefinite',action='store_true');a=parser.parse_args()
    try:run() if a.run else launch(a.indefinite)
    except Exception:
        state=read(STATE) if STATE.exists() else {}
        state.update(state='failed',error=traceback.format_exc());atomic(STATE,state);raise
