"""Resumable own-D1 campaign; frozen policies and independent scoring draws."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,math,shutil,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_general_block_response import GeneralPopulation,observe_uniform,observe_gsg,budget,clear,Topology
from scripts.pbs_general_d1_eval import TensorRows,initial,play,finish
from scripts.pbs_block_response_service import BlockD1,BlockQueryStore
from scripts.pbs_matrix_extension import prepare_legacy,make_agent,sha
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_gsg_eval import linear_draw
from scripts.pbs_d1_precision import save_state
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_own_d1_20261119')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-19_04-00-00_own_d1_search_policy_campaign.md')
SEED=191904;P=8
CONTEXT={}


def read(p,default=None):
    try:return json.loads(Path(p).read_text())
    except (OSError,ValueError):return {} if default is None else default


def event(**kw):
    row={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**CONTEXT,**kw}
    OUT.mkdir(parents=True,exist_ok=True);atomic_json(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def note(message):
    with REPORT.open('a',encoding='utf8') as f:f.write('\n\n### '+time.strftime('%d November %H:%M UTC',time.gmtime())+'\n\n'+message+'\n')


def stats(values):
    a=np.asarray(values);n=len(a)
    if not n:return None
    mean=float(a.mean());se=float(a.std(ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,win_percent=100*mean,ci95=None if se is None else [100*(mean-1.96*se),100*(mean+1.96*se)],se=se)


def publish():
    result=dict(scores={},curves={},completed=0)
    for tag in ('HALF0','GSG','A011'):
        rr=[read(p) for p in sorted((OUT/tag/'records').glob('*.json'))]
        result['completed']+=len(rr);result['scores'][tag]={};result['curves'][tag]={}
        for seat in (0,1):
            rows=sorted([r for r in rr if r['seat']==seat],key=lambda r:r['index'])
            vals=[r['score']+r['controls'][1] for r in rows]
            summary=stats(vals)
            if summary:
                summary['raw']=stats([r['score'] for r in rows])
                summary['hybrid_control']=stats([r['score']+r['controls'][0] for r in rows])
                summary['seconds']=sum(r['seconds'] for r in rows)
            result['scores'][tag][seat]=summary
            result['curves'][tag][seat]=[stats(vals[:n]) for n in range(2,len(vals)+1)]
        ss=list(result['scores'][tag].values())
        if all(s and s['se'] is not None for s in ss):
            gap=100-sum(s['win_percent'] for s in ss);radius=196*math.sqrt(sum(s['se']**2 for s in ss))
            result['scores'][tag]['gap']=dict(percent=gap,ci95=[gap-radius,gap+radius])
    atomic_json(OUT/'results.json',result)
    return result


def draws_for(tag,T):
    token=sum(ord(c) for c in tag)
    rng=np.random.default_rng(SEED+token)
    u=(np.arange(P)+rng.random(P))/P;rng.shuffle(u)
    return torch.from_numpy(np.searchsorted(np.arange(1,T+1).cumsum()/(T*(T+1)/2),u)+1)


def jobs(tag,n,T=None):
    token=sum(ord(c) for c in tag);out=[]
    T=T or (4096 if tag=='A011' else 512)
    for i in range(n):
        for seat in (1,0):
            seed=SEED+10000000+token*100000+seat*1000003+i*1009
            draw=linear_draw(np.random.default_rng(seed+97531),T)
            out.append(dict(tag=tag,seat=seat,index=i,seed=seed,draw=draw,id=f'p{seat+1}_{i:04d}'))
    return out


def chosen_batch(tag,agent):
    rows=read(OUT/'benchmarks.json',[])
    # A scalar default is a conservative compromise across query regions;
    # per-region overrides below use the measured sweep directly.
    rows=[r for r in rows if r['target']==tag and 'seconds_per_pbs' in r and r['peak_gib']<22]
    result=[]
    for key in sorted({(r['last'],r['actor']) for r in rows}):
        best=min((r for r in rows if (r['last'],r['actor'])==key),key=lambda r:r['seconds_per_pbs'])
        result.append(dict(last=key[0],actor=key[1],depth=agent.depth(key[0]),batch=best['batch']))
    return result or 4


def target(tag,a,d,t,c,hybrid):
    global CONTEXT
    CONTEXT=dict(target=tag);folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True)
    agent=GSGSearch(d,t,log=event) if tag=='GSG' else make_agent(tag,d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'},smoke=a.smoke)
    if a.smoke and tag=='GSG':agent.updates=4
    code={p:sha('scripts/'+p) for p in ('pbs_general_block_response.py','pbs_general_d1_eval.py',
        'pbs_gsg_search.py','pbs_rectangular_search.py','pbs_recursive_growth.py','pbs_dense_collection.py',
        'pbs_current_half_learning.py','pbs_half_call_baseline.py','pbs_baseline_learning.py',
        'pbs_seat_search.py','pbs_broad_avg.py','pbs_cfr_avg_numerics.py')}
    identity=dict(target=tag,seed=SEED,particles=P,model_sha256=sha('artifacts/pbs_pairwise_matrix_20261113/models/A011.pt') if tag=='A011' else None,
                  code=code,canonical_updates='4096/2048/512' if tag=='A011' else 512,
                  hidden_state='exact current block; eight weighted past particles; whole-block commitment',smoke=a.smoke)
    prior=read(folder/'manifest.json')
    if prior and prior!=identity:raise ValueError('Frozen campaign identity changed')
    atomic_json(folder/'manifest.json',identity)
    alljobs=jobs(tag,a.games,budget(agent,-1))
    if all((folder/'records'/(j['id']+'.json')).exists() for j in alljobs):return
    if shutil.disk_usage(OUT).free<8*2**30:raise RuntimeError('8 GiB disk reserve')
    ds=draws_for(tag,budget(agent,-1));x=d.new_full((1,len(d)),1/len(d));event(kind='opening_moment_setup',updates=budget(agent,-1),particles=P)
    if a.smoke:ds[0]=1  # Ensure forced off-path boundary queries have support.
    start=time.perf_counter()
    saved_opening=OUT/'preserved_openings'/tag
    if (OUT/'preserved_openings'/'manifest.json').exists():
        from scripts.pbs_saved_openings import load_opening
        bank,saved_draws=load_opening(saved_opening,identity)
        assert torch.equal(saved_draws,ds),'Saved private draw bank changed'
        event(kind='opening_loaded_from_verified_archive',target=tag)
        if tag=='GSG':extensions=read('artifacts/pbs_gsg_20261118/opening_topology.json')['extensions']
    elif tag=='GSG':
        extensions=read('artifacts/pbs_gsg_20261118/opening_topology.json')['extensions']
        bank,metrics=observe_gsg(agent,0,x,x,ds,log=event,extensions=extensions)
    else:bank=observe_uniform(agent,-1,0,x,x,ds,log=event)
    event(kind='opening_moments_ready',seconds=time.perf_counter()-start,
        ram_gib=sum(z.numel()*z.element_size() for z in (bank.mean,bank.sampled,bank.belief))/2**30)
    stores=[BlockQueryStore(folder/f'queries_p{s+1}.sqlite',dict(**identity,seat=s)) for s in (0,1)]
    batching=1 if tag=='GSG' else chosen_batch(tag,agent)
    event(kind='query_batch_configuration',batching=batching)
    Population=GeneralPopulation
    gate=read(OUT/'optimization'/'fast_query_gate.json')
    if gate.get('passed'):
        assert gate['code']=={p:sha('scripts/'+p) for p in gate['code']},'Optimized evaluator changed after validation'
        from scripts.pbs_fast_query_population import FastPopulation
        Population=FastPopulation
    attackers=[BlockD1(Population(agent,s,bank,ds,particles=P,seed=SEED,batch=batching,store=stores[s],log=event,gsg=tag=='GSG')) for s in (0,1)]
    if Population is not GeneralPopulation:
        for attacker in attackers:attacker.population.configure_fast(width=2)
    if a.smoke:
        for seat,cs in ((0,(35,45,56)),(1,(35,45,50,56))):
            hid=sum(1<<i for i in cs);event(kind='smoke_boundary_query',seat=seat,history=str(hid))
            choices=attackers[seat].choices([hid])
            assert bool(((choices==0)|(choices>hid.bit_length())).all())
        event(kind='smoke_boundary_queries_passed')
    controls=HybridRolloutControls(hybrid,t,counts=(4096,),seed=SEED+200000003,inference_rows=65536)
    pending=[j for j in alljobs if not (folder/'states'/(j['id']+'.pt')).exists() and not (folder/'records'/(j['id']+'.json')).exists()]
    if pending:
        event(kind='scoring_opening_prefixes',total=len(pending),updates=budget(agent,-1))
        groups={it:[j for j in pending if j['draw']==it] for it in {j['draw'] for j in pending}}
        before=sum(z.population.observations for z in attackers)
        def consume(it,tree,p,b,mapping=None):
            if it not in groups:return
            rows=TensorRows(tree,p,b,mapping,d,t,x,x,raw_beliefs=tag=='GSG',topology=bank.topology)
            for j in groups[it]:
                state=play(agent,attackers[j['seat']],initial(d,j['seat'],j['seed']),rows,0,controls,stop_ply=3)
                state.update(job=j,opening_draw=it)
                assert sum(z.population.observations for z in attackers)==before,'Descendant query during shared opening'
                save_state(folder/'states'/(j['id']+'.pt'),state)
                event(kind='opening_prefix_saved',seat=j['seat'],index=j['index'],done=state['done'])
        consume.iterations=set(groups)
        if tag=='GSG':
            # No need to retain full tensors for scoring draws. Only the actual
            # surviving subtree is copied by the callback.
            observe_gsg(agent,0,x,x,torch.empty(0,dtype=torch.long),edges=[],moments=False,log=event,extensions=extensions,callback=consume)
        else:
            # The callback is selective even though the solver observes all
            # updates; below the opening no callbacks run in CUDA graphs.
            observe_uniform(agent,-1,0,x,x,torch.empty(0,dtype=torch.long),edges=[],moments=False,log=event,callback=consume)
        clear(agent);gc.collect();torch.cuda.empty_cache()
    # Complete paired seat cohorts in predeclared index order. Early-ending
    # opening games are not published out of order as an apparently strong mean.
    for j in alljobs:
        path=folder/'records'/(j['id']+'.json')
        if path.exists():continue
        CONTEXT=dict(target=tag,seat=j['seat'],index=j['index'])
        event(kind='trajectory_start',planned_per_seat=a.games)
        state_path=folder/'states'/(j['id']+'.pt')
        state=torch.load(state_path,map_location='cpu',weights_only=False)
        started=time.perf_counter()
        state=finish(agent,attackers[j['seat']],state,controls,gsg=tag=='GSG',log=event,checkpoint=lambda s:save_state(state_path,s))
        record=dict(**j,score=state['score'],controls=state['controls'],seconds=time.perf_counter()-started,plies=state['plies'],actions=state['actions'],blocks=state['blocks'])
        path.parent.mkdir(parents=True,exist_ok=True);atomic_json(path,record)
        publish();event(kind='trajectory_complete',score=record['score'],controls=record['controls'],seconds=record['seconds'])
        if (j['index']+1) in (4,8,16,32,64) and j['seat']==0:
            summary=publish()['scores'][tag]
            def cell(s):return f"{s['win_percent']:.3f}% [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
            note(tag+' complete cohort, '+str(j['index']+1)+' trajectories per seat. Primary control: one-reply baseline, fixed coefficient 1.\n\n'
                 '| Policy | P1 wins [95% CI] | P2 wins [95% CI] |\n|---|---|---|\n'
                 f'| {tag} | {cell(summary[0])} | {cell(summary[1])} |\n\n'
                 'Small cohorts are exploratory; sampling intervals exclude construction-particle approximation.\n\n```json\n'+json.dumps(summary,indent=2)+'\n```')
            clear(agent)
            for att in attackers:
                att.population.rowcache.clear()
                att.population.plans={k:v for k,v in att.population.plans.items() if k[0]==0}
                att.population.plan_inputs.clear()
            if hasattr(agent,'trees'):agent.trees.clear()
            gc.collect();torch.cuda.empty_cache()
            event(kind='cohort_complete',per_seat=j['index']+1,next_target=True)
            yield tag,j['index']+1
            CONTEXT=dict(target=tag)
    for store in stores:store.close()
    event(kind='target_complete',trajectories=2*a.games)
    clear(agent);del controls,attackers,bank,agent;gc.collect();torch.cuda.empty_cache()


def main(a):
    global OUT
    if a.smoke:OUT=OUT/a.smoke_name
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic_json(OUT/'worker_pid.json',dict(pid=os.getpid()))
    d,t,c=setup();legacy=prepare_legacy()
    atomic_json(OUT/'legacy_receipt.json',legacy)
    atomic_json(OUT/'manifest.json',dict(policies=a.tags.split(','),games_per_seat=a.games,particles=P,
        scoring='independent hidden draws; exact compatible hands; reply control coefficient 1',
        targets='canonical budgets and retained blocks; no training',started=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    event(kind='loading_shared_control_policy')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    failures=[];active={tag:target(tag,a,d,t,c,hybrid) for tag in a.tags.split(',')}
    with torch.no_grad():
        while active:
            for tag in list(active):
                try:next(active[tag])
                except StopIteration:del active[tag]
                except Exception as e:
                    failures.append(dict(target=tag,error=repr(e)));event(kind='target_failed',target=tag,error=repr(e),traceback=traceback.format_exc())
                    atomic_json(OUT/'failures.json',failures)
                    note(('SMOKE TEST: ' if a.smoke else '')+'Target '+tag+' stopped safely: `'+repr(e)+'`. Other queued targets are attempted; this is not a completed evaluation.')
                    del active[tag];gc.collect();torch.cuda.empty_cache()
    event(kind='queue_failed' if failures else 'complete',failures=failures)
    if failures:raise RuntimeError(failures)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tags',default='HALF0,GSG,A011');p.add_argument('--games',type=int,default=64);p.add_argument('--smoke',action='store_true');p.add_argument('--smoke-name',default='smoke')
    main(p.parse_args())
