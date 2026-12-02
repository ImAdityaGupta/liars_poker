"""Durable two-stage experiment; one GPU worker; no old queue resumes."""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time
import traceback
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,event,sha
from scripts.control_pbs_leaf_study import identity,same
from scripts.pbs_continuation_process import running

def schedule():
    jobs=[]
    def add(label,module,args,reserve=.3,condition=None):jobs.append(dict(label=label,module=module,args=args,minimum_free_gib=reserve,condition=condition))
    for count in (128,512):
        add(f'collect_{count}','collect_pbs_continuation_games',['--train',str(count)],.6)
        for arm in ('dense','game'):add(f'fit_{count}_{arm}','fit_pbs_continuation_games',['--train',str(count),'--arm',arm],.6)
        for arm in ('dense','game'):add(f'build_{count}_{arm}','run_pbs_continuation_policy',['build','--train',str(count),'--arm',arm],2.)
        for target in (16,64):
            for arm in ('dense','game'):add(f'score_{count}_{arm}_{target}','run_pbs_continuation_policy',['score','--train',str(count),'--arm',arm,'--games',str(target)])
        for arm in ('dense','game'):add(f'precision_{count}_{arm}_64','precision_pbs_continuation_games',['--train',str(count),'--arm',arm])
    add('final_selection_screen','pbs_final_study',['--screen'])
    for arm in ('dense','game'):
        add(f'final_compare_{arm}_128','run_pbs_continuation_policy',['score','--train','512','--arm',arm,'--games','128'],condition='comparison_topup')
        add(f'final_compare_precision_{arm}_128','precision_pbs_continuation_games',['--train','512','--arm',arm],condition='comparison_topup')
    add('final_select','pbs_final_study',[])
    add('final_build','pbs_final_build',[],6.)
    for target in (16,64,128,256):
        add(f'final_attack_{target}','pbs_final_evaluate',['attack','--games',str(target)])
        add(f'final_precision_{target}','pbs_final_evaluate',['precision'])
        add(f'final_matches_{target}','pbs_final_matches',['--games',str(target)])
        add(f'final_report_{target}','report_pbs_final',[])
    add('final_report','report_pbs_final',[])
    return jobs

def supervise(matches_only=False, opponents=None, games=64):
    lock=(OUT/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert read(OUT/'checks.json').get('passed')
    assert read(OUT/'smoke_complete.json').get('passed'), 'End-to-end smoke gate not passed'
    checks=read(OUT/'final_checks/ready.json')
    assert checks.get('passed'), 'Final-policy engineering gates not passed'
    assert all(sha(ROOT/p)==digest for p,digest in checks['code'].items()), 'Code changed since release validation'
    jobs=([dict(label='final_matches_indefinite', module='pbs_final_matches',
                args=['--games',str(games),'--forever',*(['--opponents',*opponents] if opponents else [])], minimum_free_gib=5., condition=None)]
          if matches_only else schedule())
    atomic(OUT/'owner.json',identity(os.getpid()))
    for index,job in enumerate(jobs):
        done=OUT/f"tasks/{job['label']}.json"
        if not matches_only and read(done).get('complete'):continue
        if job.get('condition')=='comparison_topup' and not read(OUT/'final/selection_screen.json').get('needs_topup'):
            atomic(done,dict(complete=True,skipped=True,job=job,seconds=0,reason='64-per-seat comparison sufficient under registered rule'))
            continue
        # Guard is visible and automatically resumes if authorized cleanup adds space.
        while shutil.disk_usage(OUT).free<job['minimum_free_gib']*2**30:
            atomic(OUT/'queue.json',dict(stage='waiting_for_space',current=job,job_index=index,total_jobs=len(jobs),schedule=jobs))
            event(stage='waiting_for_space',task=job['label'],free_gib=shutil.disk_usage(OUT).free/2**30,required_gib=job['minimum_free_gib'])
            time.sleep(30)
        atomic(OUT/'queue.json',dict(stage='running',current=job,job_index=index,total_jobs=len(jobs),schedule=jobs,indefinite=matches_only,opponents=opponents or ['H152','G50','G100','G0','A011']))
        event(stage='task_start',task=job['label'],job_index=index,total_jobs=len(jobs))
        start=time.perf_counter()
        with (OUT/f"{job['label']}.log").open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.'+job['module'],*job['args']],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'worker.json',dict(**identity(child.pid),task=job['label']))
        code=child.wait()
        if code:raise RuntimeError(f"{job['label']} exited {code}; completed batches and games retained; see {job['label']}.log")
        atomic(done,dict(complete=True,job=job,seconds=time.perf_counter()-start))
    atomic(OUT/'queue.json',dict(stage='complete',schedule=jobs));event(stage='complete',note='Comparison, selected large G50 candidate, attacker panels and frozen matches complete; no old queue resumed.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--matches-only',action='store_true')
    p.add_argument('--opponents',nargs='+',choices=['H152','G50','G100','G0','A011']);p.add_argument('--games',type=int,default=64)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    assert not a.opponents or a.matches_only
    if a.launch:
        prior=read(OUT/'launch.json')
        assert not running(prior,'scripts.queue_pbs_continuation_games'), 'Experiment owner already running'
        # Refuse overlapping CUDA workers, including paused holders.
        query=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
        assert not query, 'GPU has an existing compute process: '+query
        with (OUT/'queue.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_continuation_games',*(['--matches-only'] if a.matches_only else []), '--games',str(a.games), *(['--opponents',*a.opponents] if a.opponents else [])],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        atomic(OUT/'launch.json',identity(child.pid));print(child.pid)
    else:supervise(matches_only=a.matches_only,opponents=a.opponents,games=a.games)

if __name__=='__main__':
    try:main()
    except BaseException:
        error=traceback.format_exc();prior=read(OUT/'queue.json');prior.update(stage='failed',error=error)
        atomic(OUT/'queue.json',prior);event(stage='failed',error=error);raise
