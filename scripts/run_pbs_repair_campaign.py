"""One complete repaired policy: shared opening, legal attacks, frozen matches.

The opening is recomputed for the new recipe. Scoring prefixes stop before the
first uncertain attacker query, so large solver and attacker workspaces never
coexist. Save compact prefix packets with lossless compression. No training.
"""
import argparse,copy,gc,hashlib,json,os,shutil,sys,time,traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import zstandard as zstd
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_repair_search import RepairSearch
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_ragged_reply import ShortReplySuffix
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs_general_d1_eval import TensorRows,initial,play,finish
from scripts.pbs_general_block_response import Topology,gsg_mean_rows
from scripts.pbs_gsg_eval import BlockRows,FixedOpponent,play_block,linear_draw
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs30 import atomic_json
from scripts.run_pbs_repair_diagnostic import OUT,SOURCE,REPORT,event


def savez(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('wb') as raw,zstd.ZstdCompressor(level=3).stream_writer(raw) as f:torch.save(value,f)
    temp.replace(path)


def checkpoint_scratch_directory():
    """Use the large VM's RAM filesystem for seekable checkpoint staging.

    The rolling solver checkpoint expands to about 7 GiB. Staging it on an
    almost-full experiment disk can fail even though its compressed copy fits.
    This choice is disabled on laptops and hosts without ample RAM/shm space.
    """
    if os.name!='posix':return None
    try:
        available=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()
                       if line.startswith('MemAvailable:'))
        if available>32*2**30 and shutil.disk_usage('/dev/shm').free>12*2**30:return '/dev/shm'
    except (OSError,StopIteration,ValueError):pass
    return None


def loadz(path):
    # torch.load requires seeking. Temporary spooled files bound RAM use even
    # for a complete opening mean. They live on the VM, never the laptop.
    import tempfile,shutil
    with tempfile.SpooledTemporaryFile(max_size=64<<20,dir=checkpoint_scratch_directory()) as tmp:
        with Path(path).open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as f:shutil.copyfileobj(f,tmp,16<<20)
        tmp.seek(0);return torch.load(tmp,map_location='cpu',weights_only=False)


def stats(values):
    v=np.asarray(values);m=float(v.mean());se=float(v.std(ddof=1)/len(v)**.5) if len(v)>1 else 0.
    return dict(n=len(v),win_percent=100*m,ci95=[100*(m-1.96*se),100*(m+1.96*se)])


def publish(folder):
    groups={}
    for p in (folder/'records').glob('*.json'):
        r=json.loads(p.read_text());key=f"{folder.name} / {r['opponent']} / P{r['seat']+1}"
        groups.setdefault(key,[]).append(r['controlled'])
    scores={k:stats(v) for k,v in groups.items()}
    smoke='smoke' in folder.name
    scope=('Workflow smoke only, reduced update budgets; not a playing-strength result.' if smoke else
           'Complete rebuilt policy. Short-model attackers are legal restricted attacks, not full own-D1. H152 is a fixed-opponent match.')
    atomic_json(OUT/'scores.json',dict(scores=scores,scope=scope))
    if not smoke and REPORT.exists():
        lines=['## Complete-policy evaluation','',scope,'',
               '| Policy / opponent / seat | Trajectories | Defender wins [95% CI] |',
               '|---|---:|---:|']
        for key,v in scores.items():
            lines.append(f"| {key} | {v['n']} | {v['win_percent']:.2f}% [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] |")
        text=REPORT.read_text(encoding='utf8').split('<!-- campaign-results -->')[0]
        REPORT.write_text(text+'\n<!-- campaign-results -->\n\n'+'\n'.join(lines)+'\n',encoding='utf8')


def model_attack(d,t,c,hybrid,topo,mean,seat):
    net=HalfCallValue(d,t,c).eval();net.zero_residual=True
    suffix=ShortReplySuffix(d,t,net,hybrid,topo,mean,updates=64)
    return BlockD1(SurrogatePopulation(d,t,suffix,seat,topo,mean))


def release_model_workspaces(attacks):
    """Drop regenerable query engines, retaining every cached policy result.

    These CUDA graph workspaces are idle during a defender solve. Overlapping
    them with a large solve can force an otherwise viable export over VRAM.
    Synchronize before destruction; never change model weights or public rows.
    """
    suffixes={id(a.population.suffix):a.population.suffix for a in attacks}
    active=[s for s in suffixes.values() if s.engines]
    if not active:return
    if active[0].d.is_cuda:torch.cuda.synchronize(active[0].d.device)
    for suffix in active:suffix.engines.clear()
    gc.collect()
    if active[0].d.is_cuda:torch.cuda.empty_cache()


def opening_callback(callback,attacks):
    """Do not retain an attacker's query engines inside the opening solve.

    The callback can lazily create engines even if they were released before
    preparing the opening. Completed query results remain cached unchanged.
    """
    def consume(*args):
        try:return callback(*args)
        finally:release_model_workspaces(attacks)
    return consume


def receipt(folder,recipe,allow_smoke_update=False):
    files=('pbs_repair_search.py','run_pbs_repair_campaign.py','pbs_general_d1_eval.py',
           'pbs_gsg_search.py','pbs_general_block_response.py','pbs_gsg_eval.py')
    hashes={n:hashlib.sha256((Path('scripts')/n).read_bytes()).hexdigest() for n in files}
    model_sha=hashlib.sha256(Path('artifacts/pbs_pairwise_matrix_20261113/models/A011.pt').read_bytes()).hexdigest()
    identity=dict(recipe=recipe,code=hashes,model_sha256=model_sha,seed=202611200400,private_sampling='linear; commit full block',
                  construction='public history and internal factors only',net='frozen A011',precision='highest')
    path=folder/'manifest.json'
    if path.exists():
        previous=json.loads(path.read_text())
        if previous!=identity and allow_smoke_update:
            assert folder.name.startswith('workflow_smoke'),'Only workflow fixtures allow source migrations'
            assert {k:v for k,v in previous.items() if k!='code'}=={k:v for k,v in identity.items() if k!='code'}
            token=hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            atomic_json(folder/f'manifest_before_fix_{token}.json',previous);atomic_json(path,identity)
        else:assert previous==identity,'Recipe/source changed; use a new candidate name'
    else:atomic_json(path,identity)


@torch.no_grad()
def run(a):
    folder=OUT/a.name;folder.mkdir(parents=True,exist_ok=True)
    (folder/'records').mkdir(exist_ok=True)
    d,t,c=setup();prepare_legacy();agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net;net.eval();net.requires_grad_(False)
    recipe=dict(updates=a.updates,opening_updates=a.opening_updates,late_updates=min(512,a.updates),
                support=a.support,growth_ratio=a.growth_ratio,average_leaves=True,
                selection_updates=32,passes=3,refresh=4,leaf_chunk=a.chunk,terminal_cutoff=12)
    receipt(folder,recipe,a.allow_smoke_source_update)
    search=RepairSearch(d,t,net=net,log=event,**recipe)
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    jobs=[dict(id=f'{op}_p{seat+1}_{i:04d}',opponent=op,seat=seat,index=i,
               seed=202611200400+i+100003*seat+10000019*j)
          for j,op in enumerate(('GSG_SHORT','H152','FRESH_SHORT')) for seat in (0,1) for i in range(a.games)]
    atomic_json(folder/'jobs.json',jobs)
    old_topo,old_mean,_=load_opening_mean(SOURCE/'preserved_openings/GSG')
    known=[model_attack(d,t,c,hybrid,old_topo,old_mean,s) for s in (0,1)]
    x=d.new_ones(1,len(d))/len(d)
    def ctrl(job):return HybridRolloutControls(hybrid,t,counts=(1024,),seed=job['seed']+108,
                                              action_chunk=32,inference_rows=16384)
    for phase in ('known','fresh'):
        if phase=='fresh':
            data=loadz(folder/'opening_mean.pt.zst')
            attacks=[model_attack(d,t,c,hybrid,data['topology'],data['mean'],s) for s in (0,1)]
        else:attacks=known
        search.before_prepare=lambda:release_model_workspaces(known+attacks)
        pending=[j for j in jobs if (j['opponent']=='FRESH_SHORT')==(phase=='fresh')
                 and not (folder/'prefixes'/(j['id']+'.pt.zst')).exists()
                 and not (folder/'records'/(j['id']+'.json')).exists()]
        needmean=not (folder/'opening_mean.pt.zst').exists()
        if pending or needmean:
            release_model_workspaces(known+attacks)
            gc.collect();torch.cuda.empty_cache()
            topologyfile=folder/'opening_topology.json'
            old=json.loads(topologyfile.read_text()) if topologyfile.exists() else None
            event(kind='candidate_opening_setup',phase=phase,policy=a.name,updates=a.opening_updates)
            engine,cx,cy,mapping,metrics=search.prepare(-1,0,x,x,extensions=old['extensions'] if old else None)
            if old:
                metrics['stages']=old.get('stages',[])
                metrics['initial_growth_seconds']=old.get('initial_growth_seconds',old['setup_growth_seconds'])
            else:metrics['initial_growth_seconds']=metrics['setup_growth_seconds']
            atomic_json(topologyfile,metrics)
            # The solver updates these arrays in place. Reuse the million-edge
            # topology and CPU routing arrays across every requested draw.
            # Observer calls happen before the current iterate is changed.
            opening_topology=Topology(engine.tree)
            attack_rows=TensorRows(engine.tree,engine.p,engine.sums,mapping,d,t,x,x,
                                   raw_beliefs=True,topology=opening_topology)
            fixed_rows=BlockRows(engine.tree,engine.p,engine.sums,mapping,d,t,x,x,raw_beliefs=True)
            states={};requests={}
            for j in pending:
                s=initial(d,j['seat'],j['seed']);rng=np.random.default_rng();rng.bit_generator.state=s['rng']
                draw=linear_draw(rng,a.opening_updates);s.update(rng=rng.bit_generator.state,opening_draw=draw)
                if j['opponent']=='H152':s['controls']=[0.]
                states[j['id']]=s;requests.setdefault(draw,[]).append(j)
            def consume(it,these,p,b):
                for j in these:
                    event(kind='candidate_opening_prefix',policy=a.name,phase=phase,update=it,**j)
                    s=states.pop(j['id'])
                    if j['opponent']=='H152':
                        s=play_block(d,t,fixed_rows,FixedOpponent(hybrid=hybrid),s,ctrl(j))
                    else:
                        s=play(search,attacks[j['seat']],s,attack_rows,0,stop_ply=3)
                    savez(folder/'prefixes'/(j['id']+'.pt.zst'),s)
            checkpoint_path=folder/'opening_resume.pt.zst';restored=None
            if checkpoint_path.exists():
                previous=loadz(checkpoint_path)
                if previous['phase']==phase and (not requests or min(requests)>int(previous['solver']['counter'])):
                    restored=previous['solver'];event(kind='opening_resuming',phase=phase,update=int(restored['counter']))
                del previous
            def checkpoint(solver):
                arrays=[v for values in solver.values() for v in (values if isinstance(values,list) else [values])]
                unique={v.data_ptr():v.numel()*v.element_size() for v in arrays}
                # Reserve the complete uncompressed payload for the temporary
                # file. If it cannot fit, retain the prior valid checkpoint.
                if shutil.disk_usage(folder).free<sum(unique.values())+(256<<20):
                    event(kind='checkpoint_deferred',phase=phase,update=int(solver['counter']),
                          reason='Insufficient scratch space; previous checkpoint and all prefixes retained')
                    return
                tick=time.perf_counter();savez(checkpoint_path,dict(phase=phase,solver=solver))
                event(kind='opening_checkpoint_saved',phase=phase,update=int(solver['counter']),
                      seconds=time.perf_counter()-tick,bytes=checkpoint_path.stat().st_size)
            engine.stream(cx,cy,a.opening_updates,requests,opening_callback(consume,known+attacks),
                          log=lambda **v:event(policy=a.name,phase=phase,**v),raw_beliefs=True,
                          resume=restored,checkpoint=checkpoint)
            del restored
            frontier,_=engine.frontier_scores(False)
            metrics['final_average_selfplay_frontier_mass']=float(frontier.sum())
            atomic_json(topologyfile,metrics);del frontier
            if phase=='fresh':
                edges=opening_topology.outgoing(0)
                actual=gsg_mean_rows(engine,mapping,d,t,x,x,edges,a.opening_updates,topology=opening_topology)[0].cpu()
                expected=data['mean'][edges]
                torch.testing.assert_close(actual,expected,atol=1e-7,rtol=1e-6)
                event(kind='opening_replay_verified',max_root_moment_error=float((actual-expected).abs().max()))
            if needmean:
                topo=opening_topology
                mean=gsg_mean_rows(engine,mapping,d,t,x,x,list(range(engine.tree.e)),a.opening_updates,topology=topo)[0].cpu()
                savez(folder/'opening_mean.pt.zst',dict(topology=topo,mean=mean))
            del engine,states,attack_rows,fixed_rows,opening_topology;gc.collect();torch.cuda.empty_cache()
        # Score this cohort before spending another shared pass on fresh attack.
        for j in sorted(jobs,key=lambda q:(q['index'],q['opponent'],q['seat'])):
            if (j['opponent']=='FRESH_SHORT')!=(phase=='fresh'):continue
            if a.score_limit is not None and j['index']>=a.score_limit:continue
            output=folder/'records'/(j['id']+'.json')
            if output.exists():continue
            if (OUT/'PAUSE').exists():event(kind='paused',policy=a.name);return
            prefix=folder/'prefixes'/(j['id']+'.pt.zst');resume=folder/'resume'/(j['id']+'.pt.zst')
            s=loadz(resume if resume.exists() else prefix);tick=time.perf_counter();search.defender=j['seat']
            def joblog(**v):event(policy=a.name,**j,**v)
            search.log=joblog
            event(kind='candidate_scoring',policy=a.name,**j)
            if j['opponent']=='H152':
                control=ctrl(j)
                if 'control_rng' in s:control.generator.set_state(s['control_rng'])
                while not s['done']:
                    root=s['history'];last=root.bit_length()-1;T=search.budget(last,search.updates)
                    rng=np.random.default_rng();rng.bit_generator.state=s['rng'];draw=linear_draw(rng,T);s['rng']=rng.bit_generator.state
                    xx,yy=s['x'].to(d.device),s['y'].to(d.device)
                    packet=search.sampled_block(last,root.bit_count()%2,xx,yy,T,draw)
                    rows=BlockRows(packet['tree'],packet['policy'],packet['belief'],packet['mapping'],d,t,xx,yy)
                    s=play_block(d,t,rows,FixedOpponent(hybrid=hybrid),s,control);savez(resume,s)
                    del rows,packet;gc.collect();torch.cuda.empty_cache()
            else:s=finish(search,attacks[j['seat']],s,gsg=True,log=joblog,checkpoint=lambda v:savez(resume,v))
            record=dict(**j,score=s['score'],controls=s['controls'],controlled=s['score']+sum(s['controls']),
                        actions=s['actions'],blocks=s['blocks'],seconds=time.perf_counter()-tick)
            if not np.isfinite(record['controlled']):raise ValueError('Nonfinite scoring control')
            atomic_json(output,record);publish(folder);event(kind='candidate_score_complete',policy=a.name,**record)
            gc.collect();torch.cuda.empty_cache()
    event(kind='candidate_complete',policy=a.name);publish(folder)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',default='learned_gsg2048');p.add_argument('--games',type=int,default=32)
    p.add_argument('--score-limit',type=int)
    p.add_argument('--allow-smoke-source-update',action='store_true')
    p.add_argument('--updates',type=int,default=2048);p.add_argument('--opening-updates',type=int,default=2048)
    p.add_argument('--support',choices=['original','full','protect_opponent'],default='protect_opponent')
    p.add_argument('--growth-ratio',type=float,default=1.);p.add_argument('--chunk',type=int,default=8192)
    try:run(p.parse_args())
    except Exception:event(kind='failed',error=traceback.format_exc());raise
