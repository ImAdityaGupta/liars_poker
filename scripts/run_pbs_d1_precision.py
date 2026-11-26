"""Queue a resumable N006 precision campaign after the current learner evaluation."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import make_agent, ROOT, TRAIN, sha
from scripts.pbs_block_response_service import OpeningBank, BlockPopulation, BlockD1, BlockQueryStore
from scripts.pbs_d1_precision import walk, save_bank, load_bank, save_state, sample_plan, summarize
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_n006_precision_20261117')
OLD=Path('artifacts/pbs_n006_d1_20261116')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-17_18-10-00_n006_d1_precision_and_research_direction.md')
SEED=2026111709
T=512
P=8


def read(path, default=None):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {} if default is None else default


def event(file='status.json',**kw):
    OUT.mkdir(parents=True,exist_ok=True)
    value=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/file,value)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(value)+'\n')
    print(json.dumps(value),flush=True)


def note(message):
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n\n### '+time.strftime('%d November %H:%M UTC',time.gmtime())+'\n\n'+message+'\n')


def jobs():
    result=[]
    # All confirmation prefixes are generated independently before pilot fitting.
    # Their scores are not inspected to select coefficients or sample sizes.
    for phase,ns in (('pilot',(20,64)),('confirmation',(2048,2048))):
        for seat,n in enumerate(ns):
            seed=SEED+(0 if phase=='pilot' else 100000007)+seat*1000003
            rng=np.random.default_rng(seed)
            weight=np.arange(1,T+1,dtype=float);weight/=weight.sum()
            draws=rng.choice(np.arange(1,T+1),n,p=weight)
            for i,draw in enumerate(draws):
                result.append(dict(id=f'{phase}_p{seat+1}_{i:05d}',phase=phase,seat=seat,
                                   game=i,draw=int(draw),seed=seed+500000003+1009*i))
    return result


def result_path(job):
    folder=OUT/'records';folder.mkdir(parents=True,exist_ok=True)
    return folder/(job['id']+'.json')
def prefix_path(job):return OUT/'prefixes'/(job['id']+'.pt')


def source_identity():
    old=read(OLD/'manifest.json')
    keys=('policy','model_sha256','seed','updates','particles','refresh','method','service_sha256')
    identity={k:old[k] for k in keys}
    assert identity['model_sha256']==sha(ROOT/'model_f0006.pt')
    assert identity['service_sha256']==sha('scripts/pbs_block_response_service.py')
    return identity


@torch.no_grad()
def run():
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available()
    d,t,c=setup();search=make_agent('N006',d,t,c,{}).search
    identity=source_identity()
    configuration=dict(identity=identity,seed=SEED,target_balanced_half_width_pp=1.,
        particles=P,updates=T,pilot=[20,64],confirmation_caps=[2048,2048],
        controls=['hybrid4096','one_reply_then_call'],
        scoring='Independent hidden linear draws; exact compatible-hand integration; whole retained blocks',
        precision_code_sha256=sha('scripts/pbs_d1_precision.py'))
    existing=read(OUT/'manifest.json')
    if existing and existing!=configuration:raise ValueError('Precision campaign configuration changed')
    atomic_json(OUT/'manifest.json',configuration)
    if shutil.disk_usage(OUT).free < 8*2**30:raise RuntimeError('8GiB disk reserve reached')
    event(kind='opening_cache_load')
    bank=load_bank(OUT/'opening',identity)
    if bank is None:
        assert shutil.disk_usage(OUT).free>25*2**30,'Need space for reusable opening and scoring prefixes'
        draws=BlockPopulation(search,0,T,P,seed=identity['seed']).draw_bank(0)
        event(kind='opening_cache_build',draws=len(draws),updates=T)
        started=time.perf_counter();bank=OpeningBank.build(search,T,draws,log=event)
        event(kind='opening_cache_save',gib=bank.bytes/2**30)
        save_bank(OUT/'opening',bank,identity)
        del bank;gc.collect();bank=load_bank(OUT/'opening',identity)
        event(kind='opening_cache_verified',seconds=time.perf_counter()-started,gib=bank.bytes/2**30)
    stores=[];attackers=[]
    for seat in (0,1):
        path=OUT/f'queries_p{seat+1}.sqlite'
        if not path.exists():shutil.copy2(OLD/path.name,path)
        store=BlockQueryStore(path,dict(**identity,seat=seat));stores.append(store)
        pop=BlockPopulation(search,seat,T,P,seed=identity['seed'],batch=4,store=store,
                            log=event,opening_bank=bank)
        attackers.append(BlockD1(pop))
    controls=HybridRolloutControls(Opponent55(path='artifacts/reference_hybrid152k/average_policy'),t,
        counts=(4096,),seed=SEED+900000007,inference_rows=65536)
    alljobs=jobs()
    try:
        missing=[j for j in alljobs if not prefix_path(j).exists()]
        if missing:
            event(kind='streaming_opening_prefixes',total=len(missing),updates=T)
            initial=[a.population.observations for a in attackers];began=time.perf_counter();done=0
            def consume(ids,p,b):
                nonlocal done
                for i in ids.tolist():
                    job=missing[i]
                    state=walk(search,attackers[job['seat']],job['seat'],job['seed'],controls,
                        opening_policy=p[0],opening_belief=b[0],prefix_only=True)
                    # Streaming must not trigger any descendant GPU solves.
                    assert [a.population.observations for a in attackers]==initial
                    state.update(job=job)
                    save_state(prefix_path(job),state);done+=1
                event(kind='opening_prefix_progress',completed=done,total=len(missing),seconds=time.perf_counter()-began)
            search.stream_opening(torch.tensor([j['draw'] for j in missing],device=d.device),T,consume,
                                  values=False,log=event)
            for store in stores:store.commit()
            atomic_json(OUT/'prefix_complete.json',dict(count=len(alljobs),seconds=time.perf_counter()-began))
            event(kind='opening_prefixes_saved',total=len(alljobs),seconds=time.perf_counter()-began)
        del missing;search.clear();gc.collect();torch.cuda.empty_cache()

        def score(job):
            saved=read(result_path(job))
            if saved:return saved
            if shutil.disk_usage(OUT).free<8*2**30:raise RuntimeError('8GiB disk reserve reached')
            event(kind='trajectory_start',phase=job['phase'],seat=job['seat'],game=job['game'])
            state=torch.load(prefix_path(job),map_location='cpu',weights_only=False)
            r=walk(search,attackers[job['seat']],job['seat'],job['seed'],controls,state=state,log=event)
            r.update(job);atomic_json(result_path(job),r)
            for store in stores:store.commit()
            event(kind='trajectory_complete',phase=job['phase'],seat=job['seat'],game=job['game'],seconds=r['seconds'])
            return r

        # Separate seats: finish the cheap P2 pilot without waiting for P1.
        pilots=[[],[]]
        for seat in (1,0):
            for job in alljobs:
                if job['phase']=='pilot' and job['seat']==seat:pilots[seat].append(score(job))
        plan=read(OUT/'plan.json')
        if not plan:
            plan=sample_plan(pilots);atomic_json(OUT/'plan.json',plan)
            note('Independent precision pilot completed. Frozen scoring/allocation plan:\n\n```json\n'+json.dumps(plan,indent=2)+'\n```')
        event(kind='confirmation_plan',**plan)
        records=[]
        for seat in (1,0):
            selected=[j for j in alljobs if j['phase']=='confirmation' and j['seat']==seat and j['game']<plan['planned'][seat]]
            for job in selected:
                records.append(score(job));summary=summarize(records,plan)
                atomic_json(OUT/'results.json',summary)
                event(kind='confirmation_progress',planned=plan['planned'],**summary)
        summary=summarize(records,plan)
        note('Independent confirmation finished:\n\n```json\n'+json.dumps(summary,indent=2)+'\n```')
        event(kind='complete',**summary)
    finally:
        for store in stores:store.close()


def alive_learner():
    pid=read(TRAIN/'worker_pid.json').get('pid')
    try:return b'run_pbs_dense_data.py' in Path(f'/proc/{pid}/cmdline').read_bytes()
    except OSError:return False


def coordinator():
    lock=(OUT/'coordinator.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    while alive_learner():
        event(file='queue.json',kind='waiting_for_current_evaluation',learner=read(TRAIN/'status.json').get('kind'))
        time.sleep(20)
    assert read(TRAIN/'status.json').get('kind') in ('paused','paused_or_disk_guard'),'Learner did not checkpoint-pause cleanly'
    assert (TRAIN/'checkpoint.pt').exists()
    # Test all scoring, cache and streaming changes on CUDA before the large job.
    event(file='queue.json',kind='validating')
    with (OUT/'gates.log').open('a') as f:
        code=subprocess.call([sys.executable,'-m','pytest','-q','tests/test_pbs_d1_precision.py',
                              'tests/test_pbs_block_response_service.py'],stdout=f,stderr=subprocess.STDOUT)
    if code:raise RuntimeError('D1 precision correctness gates failed; see gates.log')
    event(file='queue.json',kind='running_precision')
    with (OUT/'worker.log').open('a') as f:
        worker=subprocess.Popen([sys.executable,'-u',__file__,'--run'],stdout=f,stderr=subprocess.STDOUT)
        atomic_json(OUT/'worker_pid.json',dict(pid=worker.pid));code=worker.wait()
    event(file='queue.json',kind='resuming_learning',exit_code=code)
    if code:note('Precision worker failed; artifacts are resumable. See worker.log. The unchanged learner is resumed.')
    (TRAIN/'PAUSE').unlink(missing_ok=True)
    with (TRAIN/'supervisor.log').open('a') as f:
        child=subprocess.Popen([sys.executable,'-u','scripts/queue_pbs_dense_data.py',
            '--out',str(TRAIN),'--source','artifacts/pbs_current_half_20261116/checkpoint.pt'],
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    atomic_json(TRAIN/'launch.json',dict(pid=child.pid,resumed_after='N006 precision'))
    event(file='queue.json',kind='learning_resumed',pid=child.pid,precision_exit_code=code)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--launch',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.launch:
            with (OUT/'coordinator.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(OUT/'launch.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        elif a.run:run()
        else:coordinator()
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
