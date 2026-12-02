"""Evaluate the protected current average, then wait for verified shutdown."""
import fcntl
import json
import os
import time
import traceback
from scripts.pbs_six_frontier_study import OUT, atomic
from scripts.queue_six_frontier_fit import run


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        started=time.time()
        if not (OUT/'checkpoint_verified.json').exists():
            run('scripts.check_six_closeout',[],'checkpoint_verification',1800)
        config=json.loads((OUT/'frozen_policy.json').read_text())
        os.environ['PBS_SIX_FRONTIER_SOURCE']=config['source']
        common=['--source',config['source'],'--tag',config['tag'],'--prefix-tag','current']
        # D1 pilots use no missing external assets while the upload finishes.
        for panel in ('N0','N2'):
            run('scripts.exact_six_frontier',['integrate','--panel',panel,'--seconds','60',*common],panel+'_prefix',1800)
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games','32',*common],panel+'_32',14400)
        # Use the GPU for already-requested D1 top-ups if the laptop transfer
        # is still in progress. Completed records make the final pass a no-op.
        for panel in ('N0','N2'):
            if (OUT/'opponents_verified.json').exists():break
            n=config['panels'][panel]
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games',str(n),*common],f'{panel}_{n}',21600)
        deadline=time.time()+7200
        while not (OUT/'opponents_verified.json').exists():
            atomic(OUT/'queue.json',dict(stage='waiting_for_opponent_upload',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            if time.time()>deadline:raise TimeoutError('Opponent asset verification not received')
            time.sleep(10)
        run('scripts.check_six_frontier_references',[],'reference_checks',600)
        for panel in ('H152','2x2_50'):
            run('scripts.exact_six_frontier',['integrate','--panel',panel,'--seconds','60',*common],panel+'_prefix',1800)
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games','32',*common],panel+'_32',14400)
        for panel,n in config['panels'].items():
            run('scripts.exact_six_frontier',['score','--panel',panel,'--games',str(n),*common],f'{panel}_{n}',21600)
        result=dict(stage='all_evaluations_complete',seconds=time.time()-started,
                    policy=config['tag'],panels=config['panels'],
                    utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
                    next='Verify laptop results backup, then stop 63415361 with disk retained')
        atomic(OUT/'complete.json',result);atomic(OUT/'queue.json',result)


if __name__=='__main__':
    try:main()
    except Exception:
        failure=dict(stage='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic(OUT/'failed.json',failure);atomic(OUT/'queue.json',failure);raise
