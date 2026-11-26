"""Finish the saved learning cycle, use the empty GPU for larger probes,
then restore the same indefinite learner. No labels or optimizer are lost.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
RUN=LAB/'matrix_cycles_richer_20261122'
OUT=LAB/'opening_idea_study_20261122'


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def state(pid):
    try:return (Path(f'/proc/{pid}')/'stat').read_text().rsplit(')',1)[1].split()[0]
    except OSError:return None


def main(a):
    stop=RUN/'STOP_AFTER_CYCLE'
    assert not stop.exists(),'Never consume another owner’s boundary request'
    command=(Path(f'/proc/{a.worker}')/'cmdline').read_bytes().decode().strip('\0').split('\0')
    assert any('run_pbs_sog_matrix_cycles.py' in s for s in command)
    original=json.loads((LAB/'dashboard_active.json').read_text())
    original.update(phase='learning',last_study=OUT.name)
    stopped=False
    def log(**v):
        atomic(OUT/'full_gpu_followup.json',dict(pid=os.getpid(),worker=a.worker,
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v))
    stop.write_text('Opening full-GPU study: finish and save this cycle, then resume automatically.\n')
    log(stage='waiting_for_saved_boundary',reason='First study owns GPU; learner later completes its preserved cycle')
    try:
        deadline=time.time()+4*3600
        while state(a.worker) not in (None,'Z'):
            if time.time()>deadline:raise TimeoutError('Boundary wait exceeded four hours; do not interrupt live work')
            time.sleep(15)
        status=json.loads((RUN/'status.json').read_text())
        assert status['stage']=='complete',status
        stopped=True
        # The previous supervisor must have finished its resume/finally first.
        while state(a.coordinator) not in (None,'Z'):time.sleep(2)
        atomic(LAB/'dashboard_active.json',dict(original,phase='studies',study=OUT.name,pause_kind='boundary',
            study_description='Larger opening probes now use the entire GPU; cycle24 was completed and saved. Automatic learning resumption follows.'))
        def child(name,depth,extra,updates,mode='opening',allow_memory_failure=False):
            cmd=[sys.executable,'-u','scripts/run_pbs_opening_idea_study.py',mode,'--name',name,
                '--source','matrix_fit_review_20261122/projected_payoff.pt','--depth',str(depth),'--extra',str(extra),
                '--updates',str(updates),'--games','64']
            record=dict(stage='running',candidate=name,mode=mode,command=cmd)
            log(**record);atomic(OUT/'queue.json',record)
            with (OUT/f'{name}_{mode}.log').open('a') as f:
                r=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,timeout=3600)
            if r.returncode:
                text=(OUT/f'{name}_{mode}.log').read_text()[-12000:]
                if allow_memory_failure and ('OutOfMemoryError' in text or 'CUDA out of memory' in text):
                    atomic(OUT/f'{name}/full_gpu_memory_failure.json',dict(error=text,isolated_process=True));return
                raise RuntimeError(f'{name}/{mode} failed with exit {r.returncode}')
        child('projected256k',2,262144,4096)
        child('full4_probe',4,0,128,allow_memory_failure=True)
        child('projected256k',2,262144,4096,mode='score')
        log(stage='complete')
        atomic(OUT/'queue.json',dict(stage='complete',reason='Both opening-scale stages complete'))
    except Exception:
        log(stage='failed',error=traceback.format_exc());raise
    finally:
        if stop.exists():stop.unlink()
        if stopped:
            # A completed cycle has a valid evaluation or explicit skip record;
            # production resume validates this before any new GPU work.
            cmd=command if '--resume' in command else command+['--resume']
            with (RUN/'after_opening_study.log').open('a') as f:
                child=subprocess.Popen(cmd,cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
            worker=json.loads((RUN/'worker.json').read_text())
            worker.update(pid=child.pid,command=cmd,resumed_after='opening_scale_study')
            atomic(RUN/'worker.json',worker)
            atomic(OUT/'full_gpu_resume.json',dict(pid=child.pid,command=cmd,
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            atomic(LAB/'dashboard_active.json',original)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int,default=274864)
    p.add_argument('--coordinator',type=int,default=276159);p.add_argument('--launch',action='store_true')
    a=p.parse_args()
    if a.launch:
        with (OUT/'full_gpu_coordinator.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__,'--worker',str(a.worker),'--coordinator',str(a.coordinator)],
                cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=q.pid)))
    else:main(a)
