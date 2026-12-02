"""Pause only the continuation-study owner/worker; retain completed artifacts."""
import argparse
import os
import signal
import time
import shutil
from scripts.pbs_continuation_study import LAB,OUT,read,atomic,event
from scripts.control_pbs_leaf_study import identity,same
from scripts.pbs_continuation_process import running

def pause():
    owner=read(OUT/'launch.json'); worker=read(OUT/'worker.json')
    # A launch receipt may have an empty command during fork/exec. Resolve
    # the validated start tick/module to a fresh identity before signalling.
    module='scripts.'+read(OUT/'queue.json').get('current',{}).get('module','')
    owner=identity(owner['pid']) if running(owner,'scripts.queue_pbs_continuation_games') else {}
    worker=identity(worker['pid']) if running(worker,module) else {}
    allowed=['scripts.collect_pbs_continuation_games','scripts.fit_pbs_continuation_games',
             'scripts.run_pbs_continuation_policy','scripts.precision_pbs_continuation_games',
             'scripts.pbs_final_evaluate','scripts.pbs_final_matches','scripts.pbs_final_build',
             'scripts.report_pbs_final']
    if worker and same(worker):
        assert any(z in identity(worker['pid'])['command'] for z in allowed)
    if owner and same(owner):
        assert 'scripts.queue_pbs_continuation_games' in identity(owner['pid'])['command']
        os.kill(owner['pid'],signal.SIGSTOP)
    if worker and same(worker):
        cmd=identity(worker['pid'])['command']
        assert any(z in cmd for z in allowed)
        os.kill(worker['pid'],signal.SIGTERM)
        for _ in range(100):
            if not same(worker) or identity(worker['pid'])['state']=='Z':break
            time.sleep(.1)
        else:raise RuntimeError('Worker has not exited; do not launch tests')
    if owner and same(owner):
        os.kill(owner['pid'],signal.SIGTERM);os.kill(owner['pid'],signal.SIGCONT)
        for _ in range(100):
            if not same(owner) or identity(owner['pid'])['state']=='Z':break
            time.sleep(.1)
        else:raise RuntimeError('Owner has not exited; do not launch another queue')
    atomic(OUT/'engineering_pause.json',dict(owner=owner,worker=worker,reason='authorized final-policy engineering'))
    q=read(OUT/'queue.json');q['stage']='engineering_checks';atomic(OUT/'queue.json',q)
    event(stage='engineering_checks',note='Completed labels and scores retained; interrupted batch will resume.')

def reclaim():
    targets=[LAB/'large_solver_20261125/growth_fast16/checkpoint.pt.zst',
        LAB/'large_solver_20261125/growth_fast16/plan',
        LAB/'large_opening_20261125/checkpoint.pt.zst',
        LAB/'frozen_matrix_20261126/a011_opening_cache',
        OUT/'smoke/game/opening']
    receipt=OUT/'final_checks/approved_cleanup.json'
    if receipt.exists():print(read(receipt));return
    rows=[]
    for target in targets:
        assert target.resolve().is_relative_to(LAB.resolve()) and not target.is_symlink()
        files=list(target.rglob('*')) if target.is_dir() else [target]
        rows.append(dict(path=str(target),files=[dict(path=str(p.relative_to(LAB)),bytes=p.stat().st_size) for p in files if p.is_file()]))
    atomic(receipt,dict(approved=True,complete=False,targets=rows))
    for target in targets:
        if target.is_dir():shutil.rmtree(target)
        elif target.exists():target.unlink()
    result=dict(approved=True,complete=True,targets=rows,nominal_gib=sum(p['bytes'] for r in rows for p in r['files'])/2**30,free_gib=shutil.disk_usage(OUT).free/2**30)
    atomic(receipt,result);print({k:v for k,v in result.items() if k!='targets'})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pause',action='store_true');p.add_argument('--reclaim',action='store_true');a=p.parse_args()
    if a.pause:pause()
    if a.reclaim:reclaim()
