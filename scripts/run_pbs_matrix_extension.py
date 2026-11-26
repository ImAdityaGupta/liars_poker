"""Finite, restartable fixed-policy panel; training stays checkpoint-paused."""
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
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs_matrix_extension import ROOT, TRAIN, OLD, REPORT, CANDIDATES, make_agent, prepare_legacy, sha
from scripts.report_pbs_matrix_extension import render
from scripts.pbs55_runtime import game55, Opponent55
from scripts.run_pbs_pairwise_matrix import references
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_pairwise_search_eval import evaluate_search_pair
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import atomic_json


def initialize():
    ROOT.mkdir(parents=True,exist_ok=True)
    source=TRAIN/'model_f0006.pt'; frozen=ROOT/'model_f0006.pt'
    if not frozen.exists():shutil.copy2(source,frozen)
    assert sha(frozen)==sha(source)
    results=[]
    for agent,path in [('CALL4',Path('artifacts/pbs_call_controls_20261115/confirmation_depth4.json')),
                       ('N006',TRAIN/'eval_f0006/games.json'),
                       ('HALF0',Path('artifacts/pbs_current_half_20261116/eval_r0000/games.json'))]:
        if path.exists():
            r=json.loads(path.read_text());results.append(dict(agent=agent,opponent='H152',previous=True,
                complete=True,summary=assessment(r,[1.,1.])['unit_4096'],source=str(path)))
    if (ROOT/'results.json').exists():
        saved=json.loads((ROOT/'results.json').read_text())
        existing={(r['agent'],r['opponent']) for r in saved}
        results=saved+[r for r in results if (r['agent'],r['opponent']) not in existing]
    atomic_json(ROOT/'results.json',results)
    render(json.loads((ROOT/'results.json').read_text()),dict(kind='queued'))


def publish(agent,opponent,record,complete=True):
    path=ROOT/'results.json';results=json.loads(path.read_text())
    results=[r for r in results if (r['agent'],r['opponent'])!=(agent,opponent)]
    result=dict(agent=agent,opponent=opponent,complete=complete,previous=False,
                summary=assessment(record,[1.,1.])['unit_4096'])
    results.append(result);atomic_json(path,results)
    render(results,dict(kind='evaluating' if not complete else 'match complete'),plot=complete)


def main(a):
    initialize()
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert (TRAIN/'PAUSE').exists(), 'Training must be paused before this campaign'
    torch.set_num_threads(1);torch.manual_seed(26111645)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    assert torch.cuda.is_available(), 'CUDA required'
    d,t,c=game55('cuda');refs=references();started=time.perf_counter()
    def log(**kw):
        row=dict(job=a.job,**kw,elapsed=time.perf_counter()-started,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(ROOT/'status.json',row)
        with (ROOT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    legacy=prepare_legacy() if a.job=='gate' or a.job.startswith('pair') else None
    if a.job=='gate':
        manifest=dict(frozen_model_sha256=sha(ROOT/'model_f0006.pt'),frozen_model='dense fit 6',games_per_seat=128,
            candidate_updates=512,historical_updates='A011 original4096/2048/512',legacy=legacy,
            controls='H1524096 rollout, fixed unit coefficient, independent random stream',
            independent_private_iterates=True,retain_whole_blocks=True,resume_training=False,
            source_sha256={str(p):sha(p) for p in Path('scripts').glob('*.py')})
        atomic_json(ROOT/'manifest.json',manifest)
        op=Opponent55(refs['H152']);op.tag='H152';checks=[]
        # Real69-claim paths, both roles, whole-block streams and independent controls.
        for tag in CANDIDATES:
            engine=make_agent(tag,d,t,c,refs,smoke=True)
            provider=HybridRolloutControls(op,t,counts=(16,64),seed=919161,action_chunk=32,inference_rows=65536)
            log(kind='gate_start',agent=tag)
            raw=evaluate_claim_order(engine,op,2,lambda **kw:None,updates=4,seed=201611,controls=False)
            engine.clear()
            checked=evaluate_claim_order(engine,op,2,lambda **kw:None,updates=4,seed=201611,control_provider=provider)
            diff=float(np.max(np.abs(np.asarray(raw['scores'])-checked['scores'])));assert diff<1e-7,(tag,diff)
            checks.append(dict(agent=tag,raw_score_change=diff));engine.clear();del engine,provider;gc.collect();torch.cuda.empty_cache()
        for first,second in [('CALL4','HALF0'),('N006','A011')]:
            engines=[make_agent(tag,d,t,c,refs,smoke=True) for tag in (first,second)]
            for s in engines:assert s.budget(-1,4096)==4 and s.budget(35,4096)==4
            log(kind='pair_gate_start',agent=first,opponent=second)
            provider=HybridRolloutControls(op,t,counts=(16,64),seed=719161,action_chunk=32,inference_rows=65536)
            r=evaluate_search_pair(engines,2,log,seed=919612,updates=4,control_provider=provider)
            assert np.isfinite(r['scores']).all() and np.isfinite(r['controls']).all()
            checks.append(dict(pair=[first,second],seconds=r['seconds']))
            for engine in engines:engine.clear()
            del engines,engine,provider;gc.collect();torch.cuda.empty_cache()
        atomic_json(ROOT/'gates.json',dict(passed=True,checks=checks));log(kind='gate_complete',checks=checks);return
    assert json.loads((ROOT/'gates.json').read_text())['passed']
    path=ROOT/(a.job+'.json')
    if path.exists() and json.loads(path.read_text()).get('complete'):log(kind='already_complete');return
    op_control=Opponent55(refs['H152'])
    seed=261116000+sum((i+1)*ord(ch) for i,ch in enumerate(a.job))
    provider=HybridRolloutControls(op_control,t,counts=(1024,4096),seed=seed+500000003,action_chunk=256,inference_rows=65536)
    if a.job.startswith('hybrid_'):
        tag=a.job.removeprefix('hybrid_');engine=make_agent(tag,d,t,c,refs)
        ops=[Opponent55(refs[key]) for key in ('H074','H152')]
        for op,key in zip(ops,('H074','H152')):op.tag=key
        log(kind='match_start',agent=tag,opponents=['H074','H152'],games_per_seat=128)
        def partial(record):
            atomic_json(ROOT/(a.job+'_partial.json'),record)
            for r in record['comparisons']:publish(tag,r['opponent'],r,complete=False)
        record=evaluate_claim_order(engine,ops,128,log,updates=512,seed=seed,control_provider=provider,
            cohort_size=32,cohort_callback=partial)
        atomic_json(path,record)
        for r in record['comparisons']:publish(tag,r['opponent'],r)
    else:
        _,first,second=a.job.split('_');engines=[make_agent(tag,d,t,c,refs) for tag in (first,second)]
        log(kind='match_start',agent=first,opponent=second,games_per_seat=128)
        record=evaluate_search_pair(engines,128,log,seed=seed,updates=4096,control_provider=provider)
        atomic_json(path,record);publish(first,second,record)
    log(kind='match_complete',seconds=record['seconds'])


def queue():
    initialize()
    jobs=['gate','hybrid_N006','hybrid_HALF0','hybrid_CALL4','pair_N006_HALF0',
          'pair_N006_A011','pair_HALF0_A011','pair_CALL4_A011']
    atomic_json(ROOT/'queue.json',dict(jobs=jobs,training='paused',resume_after=False))
    for index,job in enumerate(jobs):
        if job=='gate' and (ROOT/'gates.json').exists() and json.loads((ROOT/'gates.json').read_text()).get('passed'):continue
        if (ROOT/(job+'.json')).exists() and json.loads((ROOT/(job+'.json')).read_text()).get('complete'):continue
        if shutil.disk_usage(ROOT).free<8*2**30:raise RuntimeError('Below8GiB disk guard')
        atomic_json(ROOT/'supervisor.json',dict(kind='running',job=job,index=index,total=len(jobs)))
        with (ROOT/(job+'.log')).open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__,'--job',job],stdout=f,stderr=subprocess.STDOUT)
            atomic_json(ROOT/'worker_pid.json',dict(pid=p.pid,job=job));code=p.wait()
        if code:raise RuntimeError(f'{job} exited{code}; remaining queue held, see job log')
    atomic_json(ROOT/'supervisor.json',dict(kind='complete',training='paused'))
    atomic_json(ROOT/'status.json',dict(kind='complete',utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    render(json.loads((ROOT/'results.json').read_text()),dict(kind='complete'),plot=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job');p.add_argument('--queue',action='store_true');p.add_argument('--launch',action='store_true');p.add_argument('--publish',action='store_true')
    a=p.parse_args()
    try:
        if a.publish:
            render(json.loads((ROOT/'results.json').read_text()),json.loads((ROOT/'status.json').read_text()),plot=True)
        elif a.launch:
            initialize()
            with (ROOT/'supervisor.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,'--queue'],stdin=subprocess.DEVNULL,stdout=f,
                    stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(ROOT/'launch.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid,report=str(REPORT))))
        elif a.queue:queue()
        else:main(a)
    except Exception:
        ROOT.mkdir(parents=True,exist_ok=True)
        atomic_json(ROOT/'failure.json',dict(error=traceback.format_exc(),job=a.job));raise
