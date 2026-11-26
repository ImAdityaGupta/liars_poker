"""Matched whole-game screen of compact HALF0 suffixes; original jobs stay paused."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import hashlib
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
from scripts.pbs_block_response_service import BlockPopulation, BlockD1
from scripts.pbs_compact_block_search import CompactBlockSearch
from scripts.pbs_d1_precision import load_bank, walk, save_state
from scripts.pbs_handoff_study import HandoffSearch, statistics
from scripts.pbs_matrix_extension import make_agent
from scripts.smoke_pbs_compact_block import ReadThroughStore
from scripts.run_pbs30 import atomic_json

BASE = Path('artifacts/pbs_n006_precision_20261117')
OLD = Path('artifacts/pbs_handoff_20261118')
OUT = Path('artifacts/pbs_recursive_matches_20261118')
DOC = Path('docs/experiments/showdown_rank6/2026-11-18_13-30-00_compact_recursive_whole_game_comparison.md')
VARIANTS = ('N006', 'CG246', 'CG46')
RECIPE = dict(max_depth=6, mass_budget=1e-4, selection_updates=16, passes=3,
              added_edges=16000, deviation_share=.25, terminal_cutoff=12)


class ReportingHandoff(HandoffSearch):
    progress = None

    def solve(self, *args, **kw):
        if isinstance(self.suffix, CompactBlockSearch):kw['log']=self.progress
        return super().solve(*args,**kw)


def read(path): return json.loads(Path(path).read_text())


def event(**kw):
    v = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **kw)
    atomic_json(OUT/'status.json', v)
    with (OUT/'events.jsonl').open('a') as f: f.write(json.dumps(v)+'\n')
    print(json.dumps(v), flush=True)


def verify_pause():
    for pid in (11478,11611,30932,31200):
        p=Path(f'/proc/{pid}/status')
        assert not p.exists() or 'T (stopped)' in p.read_text(), f'Old job {pid} is unexpectedly active'


def interval(values, field='win_percent'):
    a=np.asarray(values,dtype=float)
    if not len(a): return None
    mean=float(a.mean()); se=float(a.std(ddof=1)/len(a)**.5) if len(a)>1 else None
    return dict(n=len(a), **{field:100*mean}, se=se,
        ci95=None if se is None else [100*(mean-1.96*se),100*(mean+1.96*se)])


def summarize(rows, games):
    result=statistics(rows)
    balanced={};pairs={}
    tags=('N006','HALF2','HALF4','CG246','CG46')
    for tag in tags:
        seats=[]
        for seat in (0,1):
            rr=[r for r in rows if r['seat']==seat and r['variant']==tag]
            z=interval([r['score']+r['controls'][-1] for r in rr])
            if z:
                z.update(raw=interval([r['score'] for r in rr]),
                    suffix_streams=sum(r.get('suffix_solves',r.get('new_solves',0))>0 for r in rr),
                    new_seconds=sum(r.get('wall_seconds',0) for r in rr if not r.get('reused')))
                result[f'p{seat+1}']['individual'][tag].update(z)
            seats.append(z)
        if all(z and z['se'] is not None for z in seats):
            mean=sum(z['win_percent'] for z in seats)/2
            half=100*1.96*.5*np.sqrt(sum(z['se']**2 for z in seats))
            balanced[tag]=dict(win_percent=mean,ci95=[mean-half,mean+half],n=[z['n'] for z in seats])
    for seat in (0,1):
        pairs[f'p{seat+1}']={}
        for baseline in ('N006','HALF2','HALF4','CG246'):
            refs={r['game']:r for r in rows if r['seat']==seat and r['variant']==baseline}
            for candidate in ('CG246','CG46'):
                if candidate==baseline:continue
                delta=[r['score']+r['controls'][-1]-refs[r['game']]['score']-refs[r['game']]['controls'][-1]
                    for r in rows if r['seat']==seat and r['variant']==candidate and r['game'] in refs]
                z=interval(delta,'gain_pp')
                if z:pairs[f'p{seat+1}'][candidate+' - '+baseline]=z
    count=sum(r['variant'] in VARIANTS for r in rows)
    result.update(balanced=balanced,paired_comparisons=pairs,completed=count,total=games*2*len(VARIANTS),
        complete=count==games*2*len(VARIANTS),planned_per_seat=games,
        estimator='exact compatible-hand integration plus fixed unit one-reply action control',
        inference='Exploratory matched screen; descriptive 95% Monte Carlo intervals, conditional on frozen D1(N006).')
    return result


def publish(games):
    rows=[read(p) for p in sorted((OUT/'records').glob('*.json'))]
    result=summarize(rows,games);atomic_json(OUT/'results.json',result)
    return result


def record_path(tag,seat,game):return OUT/'records'/f'{tag}_confirmation_p{seat+1}_{game:05d}.json'


def validate_score(score):
    # Float64 reductions of a normalized joint can exceed one by a few ULPs.
    # Keep the original estimate (and unbounded control variate), never clip it.
    raw = score['score']
    if not np.isfinite(raw) or not -1e-12 <= raw <= 1+1e-12:
        raise ValueError(f'Invalid raw trajectory score: {raw!r}')
    if not np.isfinite(score['controls']).all():
        raise ValueError(f'Nonfinite trajectory controls: {score["controls"]!r}')


def import_saved(games,identity):
    old=read(OLD/'manifest.json')
    assert old['attacker']==identity, 'Historical attacker identity mismatch'
    imported=0
    for game in range(games):
        for seat in (0,1):
            for tag in ('N006','HALF2','HALF4'):
                name=f'{tag}_confirmation_p{seat+1}_{game:05d}.json'
                source=OLD/'records'/name;dest=OUT/'records'/name
                if dest.exists() or not source.exists():continue
                r=read(source)
                assert (r['variant'],r['seat'],r['game'])==(tag,seat,game)
                r.update(reused=True,reused_from=str(source),wall_seconds=0.)
                atomic_json(dest,r);imported+=1
    return imported


def update_report(games):
    subprocess.run([sys.executable,'scripts/report_pbs_recursive_matches.py'],check=True)


@torch.no_grad()
def run(a):
    verify_pause();d,t,c=setup();identity=read(BASE/'manifest.json')['identity']
    identity_record=dict(attacker=identity,games=a.games,variants=list(VARIANTS),recipe=RECIPE,
        opening='Unchanged N006 saved confirmation prefixes; no conditioning on reaching the suffix',
        final_updates=512,streams='0 through games-1 in each seat; all are included',
        control_coefficients=[0.,1.],seats=[0,1])
    manifest=OUT/'manifest.json'
    if manifest.exists():assert read(manifest)['identity']==identity_record,'Cannot mix experiment identities'
    hashes={}
    for filename in ('run_pbs_recursive_matches.py','pbs_rectangular_search.py','pbs_recursive_growth.py',
                     'pbs_compact_block_search.py','pbs_d1_precision.py','pbs_block_response_service.py'):
        content=(Path('scripts')/filename).read_bytes();digest=hashlib.sha256(content).hexdigest();hashes[filename]=digest
        path=OUT/'source'/digest/filename;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content)
    if manifest.exists():assert read(manifest)['source_sha256']==hashes,'Source changed during resumable comparison'
    atomic_json(manifest,dict(identity=identity_record,source_sha256=hashes))
    for game in range(a.games):
        for seat in (0,1):
            assert (BASE/'prefixes'/f'confirmation_p{seat+1}_{game:05d}.pt').exists()
    imported=import_saved(a.games,identity);publish(a.games);update_report(a.games)
    event(kind='loading_verified_opening',imported_records=imported,planned=a.games)
    bank=load_bank(BASE/'opening',identity)
    model=make_agent('N006',d,t,c,{}).search
    agents={'N006':model,'CG246':CompactBlockSearch(model,base_depth=2,**RECIPE),
            'CG46':CompactBlockSearch(model,base_depth=4,**RECIPE)}
    stores=[];attackers={}
    for seat in (0,1):
        store=ReadThroughStore(OLD/f'queries_p{seat+1}.sqlite',OUT/f'queries_p{seat+1}.sqlite',dict(**identity,seat=seat))
        stores.append(store)
        population=BlockPopulation(model,seat,512,8,seed=identity['seed'],batch=4,store=store,
            log=lambda **kw:event(**(dict(stage='attacker_cache')|kw)),opening_bank=bank)
        attackers[seat]=BlockD1(population)
    began=time.perf_counter();fresh=0
    try:
        for game in range(a.games):
            for seat in (0,1):
                job=f'confirmation_p{seat+1}_{game:05d}'
                prefix=torch.load(BASE/'prefixes'/(job+'.pt'),map_location='cpu',weights_only=False)
                for tag in VARIANTS:
                    dest=record_path(tag,seat,game)
                    if dest.exists():continue
                    if (OUT/'PAUSE').exists():event(kind='paused');return
                    if shutil.disk_usage('.').free<10*2**30:event(kind='paused_disk_guard');return
                    current=publish(a.games)
                    event(kind='trajectory_start',variant=tag,seat=seat,game=game,
                        completed=current['completed'],total=current['total'])
                    positions=[]
                    def record(position):
                        position.update(variant=tag,seat=seat,game=game)
                        if tag!='N006':position['metrics']=agents[tag].last_metrics
                        positions.append(position)
                    proxy=ReportingHandoff(model,agents[tag],record);proxy.history=prefix.get('history',0)
                    def progress(**kw):
                        proxy.action(kw)
                        event(**(dict(variant=tag,seat=seat,game=game,completed=current['completed'],total=current['total'])|kw))
                    proxy.progress=progress
                    start=time.perf_counter()
                    score=walk(proxy,attackers[seat],seat,prefix['job']['seed'],state=prefix,log=progress)
                    validate_score(score)
                    score.update(variant=tag,seat=seat,game=game,wall_seconds=time.perf_counter()-start,
                        source_prefix=job,suffix_solves=len(positions),reused=False)
                    save_state(OUT/'positions'/f'{tag}_{job}.pt',positions)
                    atomic_json(dest,score)
                    for store in stores:store.commit()
                    for agent in agents.values():agent.clear()
                    fresh+=1;current=publish(a.games)
                    event(kind='trajectory_complete',variant=tag,seat=seat,game=game,
                        completed=current['completed'],total=current['total'],score=score['score'],
                        controlled_score=score['score']+score['controls'][-1],seconds=score['wall_seconds'],
                        elapsed_seconds=time.perf_counter()-began)
            if (game+1)%4==0:update_report(a.games)
        publish(a.games);update_report(a.games)
        event(kind='complete',completed=a.games*2*len(VARIANTS),total=a.games*2*len(VARIANTS),fresh=fresh)
    finally:
        for store in stores:store.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=64);p.add_argument('--launch',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'records').mkdir(exist_ok=True)
    if a.launch:
        verify_pause();receipt=OUT/'worker_pid.json'
        if receipt.exists():
            pid=read(receipt)['pid'];path=Path(f'/proc/{pid}/cmdline')
            assert not path.exists() or b'run_pbs_recursive_matches.py' not in path.read_bytes(),'Already running'
        with (OUT/'worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--games',str(a.games)],stdin=subprocess.DEVNULL,
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(receipt,dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
    else:
        try:run(a)
        except Exception:
            event(kind='failed',error=traceback.format_exc());raise
