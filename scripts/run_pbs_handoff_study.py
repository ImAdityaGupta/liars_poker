"""Isolated handoff study on the research GPU; resumable per trajectory."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import sys
import subprocess
import time
import traceback
import shutil
import hashlib
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import make_agent
from scripts.pbs_block_response_service import BlockPopulation, BlockD1, BlockQueryStore
from scripts.pbs_d1_precision import load_bank, walk, save_state
from scripts.pbs_handoff_study import FourPlyCurrentHalf, HandoffSearch, snapshot_sqlite, statistics
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.run_pbs30 import atomic_json
from scripts.pbs_adaptive_half import AdaptiveHalfSearch

BASE=Path('artifacts/pbs_n006_precision_20261117')
OUT=Path('artifacts/pbs_handoff_20261118')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-18_04-15-00_handoff_depth_and_branch_selection.md')


def read(path):
    return json.loads(Path(path).read_text())


def event(**kw):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def note(text):
    with REPORT.open('a',encoding='utf8') as f:
        f.write('\n### '+time.strftime('%H:%M UTC',time.gmtime())+'\n\n'+text+'\n')


def verify_pause():
    for pid in (11478,11611):
        state=Path(f'/proc/{pid}/status').read_text()
        assert 'T (stopped)' in state, f'Precision process {pid} is not paused'


def summary():
    rows=[read(p) for p in sorted((OUT/'records').glob('*.json'))]
    value=statistics(rows)
    value['splits']=dict(pilot=statistics([r for r in rows if r['game']<16]),
        confirmation=statistics([r for r in rows if r['game']>=16]))
    atomic_json(OUT/'results.json',value)
    return value


@torch.no_grad()
def run(a):
    verify_pause();d,t,c=setup()
    identity=read(BASE/'manifest.json')['identity']
    event(kind='loading_verified_opening')
    bank=load_bank(BASE/'opening',identity)
    model=make_agent('N006',d,t,c,{}).search
    half=make_agent('HALF0',d,t,c,{}).search
    half4=FourPlyCurrentHalf(d,t,half.net,refresh=4,batches=(8,16,64),adaptive=True,
        opening_updates=512,deep_updates=512,terminal_updates=512)
    agents=dict(N006=model,HALF2=half,HALF4=half4)
    grow_config=dict(fraction=a.grow_fraction,probe_updates=a.grow_updates,passes=a.grow_passes)
    previous=OUT/'grow_config.json'
    if previous.exists() and read(previous)!=grow_config:
        assert not list((OUT/'records').glob('GROW_*.json')),'Cannot mix different growing-tree policies under one label'
    atomic_json(previous,grow_config)
    agents['GROW']=AdaptiveHalfSearch(d,t,half.net,refresh=4,batches=(8,16,64),adaptive=True,
        opening_updates=512,deep_updates=512,terminal_updates=512,
        **grow_config)
    # The frozen pilot selected coefficient zero for hybrid rollouts and one
    # for the deterministic reply control. Avoid unused noisy rollout work.
    # Prefix controls retain their original two slots; walk updates the last.
    controls=None
    attackers={};stores=[]
    for seat in a.seats:
        path=OUT/f'queries_p{seat+1}.sqlite'
        snapshot_sqlite(BASE/path.name,path)
        store=BlockQueryStore(path,dict(**identity,seat=seat));stores.append(store)
        pop=BlockPopulation(model,seat,512,8,seed=identity['seed'],batch=4,store=store,
            log=event,opening_bank=bank)
        attackers[seat]=BlockD1(pop)
    sources={}
    for filename in ('pbs_handoff_study.py','pbs_adaptive_half.py','pbs_selective_frontier.py','pbs_half_direct_fast.py','run_pbs_handoff_study.py'):
        content=(Path('scripts')/filename).read_bytes();sources[filename]=hashlib.sha256(content).hexdigest()
        dest=OUT/'source'/sources[filename]/filename;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
    atomic_json(OUT/'manifest.json',dict(policy='N006 opening + alternative suffix',
        attacker=identity, variants=list(agents),games=a.games,seats=a.seats,
        growing_tree=grow_config,source_sha256=sources,
        seeds='Unmodified confirmation prefix streams in ascending index order',
        controls='unit one-reply only; unused hybrid prefix slot retained',
        precision_processes_suspended=[11478,11611]))
    try:
        for game in range(a.start,a.games):
            for seat in a.seats:
                job_id=f'confirmation_p{seat+1}_{game:05d}'
                prefix=torch.load(BASE/'prefixes'/(job_id+'.pt'),map_location='cpu',weights_only=False)
                for tag in a.variants:
                    path=OUT/'records'/f'{tag}_{job_id}.json'
                    if path.exists():continue
                    if (OUT/'PAUSE').exists():
                        event(kind='paused_at_trajectory_boundary');return
                    if shutil.disk_usage('.').free<10*2**30:
                        event(kind='paused_disk_guard',free_gib=shutil.disk_usage('.').free/2**30);return
                    event(kind='trajectory_start',variant=tag,seat=seat,game=game)
                    positions=[]
                    def record(p):
                        p.update(variant=tag,seat=seat,game=game,source_prefix=job_id)
                        positions.append(p)
                    proxy=HandoffSearch(model,agents[tag],record)
                    proxy.history=prefix.get('history',0)
                    def progress(**kw):
                        proxy.action(kw)
                        event(**(dict(variant=tag,seat=seat,game=game)|kw))
                    began=time.perf_counter()
                    r=walk(proxy,attackers[seat],seat,prefix['job']['seed'],controls,
                        state=prefix,log=progress)
                    r.update(variant=tag,seat=seat,game=game,wall_seconds=time.perf_counter()-began,
                        source_prefix=job_id)
                    # N006 replay must reproduce the saved original trajectory.
                    original=BASE/'records'/(job_id+'.json')
                    if tag=='N006' and original.exists():
                        old=read(original)
                        r['replay_score_error']=abs(r['score']-old['score'])
                        r['replay_control_error']=abs(r['controls'][-1]-old['controls'][-1])
                        assert r['replay_score_error']<2e-6 and r['replay_control_error']<2e-6,(r,old)
                        assert r['plies']==old['plies']
                    save_state(OUT/'positions'/f'{tag}_{job_id}.pt',positions)
                    path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,r)
                    for store in stores:store.commit()
                    event(kind='trajectory_complete',**r)
                    summary()
                    for s in agents.values():s.clear()
                    gc.collect();torch.cuda.empty_cache()
            if (game+1)%16==0:
                current=summary()
                lines=[f'Progress: {game+1} matched streams scheduled per seat. Fixed D1(N006); no own-attacker claim.',
                    '', '| Suffix | Seat | N | Win % [descriptive 95% CI] |', '|---|---|---|---|']
                for label in ('p1','p2'):
                    for tag,z in current[label]['individual'].items():
                        ci=z['ci95'];text='pending' if ci is None else f'{ci[0]:.3f}, {ci[1]:.3f}'
                        lines.append(f"| {tag} | {label.upper()} | {z['n']} | {z['win_percent']:.3f} [{text}] |")
                note('\n'.join(lines))
        results=summary();note('Matched handoff screen completed for '+str(a.games-a.start)+
            ' streams per requested seat. Descriptive results:\n\n```json\n'+json.dumps(results,indent=2)+'\n```')
        event(kind='complete',results=results)
    finally:
        for store in stores:store.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=16)
    p.add_argument('--start',type=int,default=0);p.add_argument('--seats',type=int,nargs='+',default=[0,1])
    p.add_argument('--variants',nargs='+',default=['N006','HALF2','HALF4'])
    p.add_argument('--launch',action='store_true')
    p.add_argument('--wait-pid',type=int)
    p.add_argument('--grow-passes',type=int,default=2)
    p.add_argument('--grow-updates',type=int,default=128)
    p.add_argument('--grow-fraction',type=float,default=.1)
    a=p.parse_args()
    try:
        if a.launch:
            verify_pause();OUT.mkdir(parents=True,exist_ok=True)
            pid_file=OUT/'worker_pid.json'
            if pid_file.exists():
                old=read(pid_file)['pid'];proc=Path(f'/proc/{old}/cmdline')
                assert not proc.exists() or b'run_pbs_handoff_study.py' not in proc.read_bytes(),'Study is already running'
            with (OUT/'worker.log').open('a') as f:
                child=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],
                    stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            atomic_json(pid_file,dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
        else:
            if a.wait_pid:
                event(kind='waiting',pid=a.wait_pid)
                while Path(f'/proc/{a.wait_pid}').exists():time.sleep(10)
            run(a)
    except Exception:
        event(kind='failed',error=traceback.format_exc());raise
