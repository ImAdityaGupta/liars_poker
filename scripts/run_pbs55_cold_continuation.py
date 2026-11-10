"""Run the saved cold candidate through the existing feature-learning loop."""
import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_pbs30 import atomic_json


def read(path):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def main(a):
    import os
    os.chdir(ROOT)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    warm=Path('artifacts/pbs55_call_features_20261109')
    model=Path('artifacts/pbs55_pipeline_20261109/model_cold_all_residual.pt')
    replay=Path('artifacts/pbs55_fresh_data_20261108/checkpoint.pt')
    def log(kind,**kw):
        state=dict(kind=kind,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        atomic_json(out/'runner_status.json',state)
        if kind in ('waiting_for_warm_checkpoint','checking_cold_candidate','runner_failed'):
            atomic_json(out/'status.json',state)
        print(json.dumps(state),flush=True)
    # A second queue launcher must not start duplicate pilot/main subprocesses.
    with (out/'runner.lock').open('a') as runner_lock:
        fcntl.flock(runner_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            state=read(warm/'status.json')
            ready=state.get('kind') in ('paused','completed','failed','disk_guard')
            available=False
            if ready:
                with Path('artifacts/pbs18_20261103/owner.lock').open('a') as owner:
                    try:
                        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        available=True
                    except BlockingIOError:pass
            if available:break
            log('waiting_for_warm_checkpoint',warm_round=state.get('round'),warm_stage=state.get('kind'),
                note='Warm PAUSE requested; finish and save its current round, then launch cold candidate.')
            time.sleep(15)
        log('checking_cold_candidate',note='No training overlap; exact saved cold residual checkpoint.')
        if not (out/'input_manifest.json').exists():
            import torch
            z=torch.load(model,map_location='cpu',weights_only=False)
            assert z['variant']=='all' and z['head']=='residual' and z['width']==512
            assert z['optimizer']['state'], 'Continue fitted Adam state, not a fresh optimizer'
            del z
            files=[model,replay,Path('scripts/run_pbs55_feature_learning.py'),
                Path('scripts/run_pbs55_cold_continuation.py'),Path('scripts/pbs_pipeline_runtime.py'),
                Path('scripts/pbs_pipeline_research.py'),Path('scripts/pbs55_query_learning.py'),
                Path('scripts/pbs55_weighted_learning.py'),Path('scripts/pbs_halfstep_queries.py')]
            atomic_json(out/'input_manifest.json',dict(files=[dict(path=str(p),bytes=p.stat().st_size,
                sha256=digest(p)) for p in files],architecture=dict(variant='all',head='residual',width=512),
                warm_pause=state,seed=8110901,
                note='Same original replay/holdout as warm initialization; own saved model and Adam.'))
        base=[sys.executable,'scripts/run_pbs55_feature_learning.py','--out',str(out),
              '--initial-model',str(model),'--replay-checkpoint',str(replay),'--hours',str(a.hours)]
        stages=[('capture_gate',[sys.executable,'scripts/pbs_dual_capture_gate.py','--model',str(model),
            '--out',str(out/'halfstep_gate')]),
            ('first_round_and_pilot',base+['--pilot-rounds','1']),('continued_learning',base)]
        for name,command in stages:
            if name=='capture_gate' and read(out/'halfstep_gate/gate.json').get('passed'):continue
            if name=='first_round_and_pilot' and any(e['label']=='pilot1' for e in read(out/'summary.json').get('evaluations',[])):continue
            for attempt in range(1,4):
                log(name,attempt=attempt,command=command)
                with (out/'runner.log').open('a') as stream:
                    result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
                if result.returncode==0:break
                if attempt==3:
                    log('runner_failed',stage=name,returncode=result.returncode)
                    raise RuntimeError(f'{name} failed three attempts; artifacts retained')
                time.sleep(30)
            state=read(out/'status.json')
            if state.get('kind') in ('paused','disk_guard'):
                log('stopped_at_boundary',reason=state['kind']);return
        log('finished',note='Six-hour cold continuation and final evaluation complete; both candidates preserved.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='artifacts/pbs55_cold_features_20261109')
    p.add_argument('--hours',type=float,default=6)
    main(p.parse_args())
