"""Finite GSG whole-game evaluation; no training or automatic old-job resume."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,gc,hashlib,io,json,sqlite3,subprocess,sys,time,traceback,zlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_gsg_eval import initial_state,BlockRows,play_block,finish_game,FixedOpponent
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs_d1_precision import save_state,load_bank
from scripts.pbs_matrix_extension import make_agent
from scripts.pbs_block_response_service import BlockPopulation,BlockD1
from scripts.smoke_pbs_compact_block import ReadThroughStore
from scripts.run_pbs30 import atomic_json

OUT=Path('artifacts/pbs_gsg_20261118')
BASE=Path('artifacts/pbs_n006_precision_20261117')
RECIPE=dict(growth_ratio=1.,passes=3,selection_updates=32,max_depth=8,mass_budget=1e-4,
            deviation_share=.25,terminal_cutoff=12)

class CachedAttackerStore(ReadThroughStore):
    """Reuse both earlier cache layers, with an isolated GSG writer."""
    def __init__(self,seat,identity):
        super().__init__(f'artifacts/pbs_handoff_20261118/queries_p{seat+1}.sqlite',
            OUT/f'queries_p{seat+1}.sqlite',identity)
        path=Path(f'artifacts/pbs_recursive_matches_20261118/queries_p{seat+1}.sqlite')
        self.recent=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        expected=json.dumps(dict(schema='block-d1-v1',target=identity),sort_keys=True)
        assert self.recent.execute('SELECT identity FROM metadata').fetchone()[0]==expected

    def get(self,kind,hid):
        value=super().get(kind,hid)
        if value is not None:return value
        row=self.recent.execute('SELECT data FROM block_arrays WHERE kind=? AND hid=?',
            (kind,hex(int(hid)))).fetchone()
        if row is None:return None
        with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as f:
            return tuple(f[k].copy() for k in sorted(f.files))

    def close(self):
        self.recent.close();super().close()

def log(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    atomic_json(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def statistics(rows):
    if not rows:return None
    values=np.array([r['score']+sum(r['controls']) for r in rows]);n=len(values)
    mean=float(values.mean());se=float(values.std(ddof=1)/n**.5) if n>1 else None
    return dict(n=n,win_percent=100*mean,ci95=None if se is None else [100*(mean-1.96*se),100*(mean+1.96*se)],
                raw_win_percent=100*float(np.mean([r['score'] for r in rows])))

def publish(jobs):
    rows=[json.loads(p.read_text()) for p in sorted((OUT/'records').glob('*.json'))]
    result=dict(completed=len(rows),total=len(jobs),scores={},curves={})
    for op in sorted({j['opponent'] for j in jobs}):
        result['scores'][op]={};result['curves'][op]={}
        for seat in (0,1):
            rr=sorted([r for r in rows if r['opponent']==op and r['seat']==seat],key=lambda r:r['game'])
            result['scores'][op][str(seat)]=statistics(rr)
            result['curves'][op][str(seat)]=[statistics(rr[:i]) for i in range(2,len(rr)+1)]
    atomic_json(OUT/'results.json',result);return result

def record(job,state):
    if not np.isfinite(state['score']) or not -1e-12<=state['score']<=1+1e-12:
        raise ValueError('Invalid integrated terminal score')
    if not np.isfinite(state['controls']).all():raise ValueError('Invalid control')
    row={k:v for k,v in state.items() if k not in ('joint','x','y','rng','control_rng')}
    row.update(job,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(OUT/'records'/(job['id']+'.json'),row)

def source_receipt():
    files=['pbs_gsg_search.py','pbs_gsg_eval.py','run_pbs_gsg.py','pbs_rectangular_search.py',
           'pbs_recursive_growth.py','pbs_hybrid_rollout_controls.py','pbs_block_response_service.py']
    hashes={};folder=OUT/'source';folder.mkdir(exist_ok=True)
    for name in files:
        content=(Path('scripts')/name).read_bytes();sha=hashlib.sha256(content).hexdigest();hashes[name]=sha
        dest=folder/sha/name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(content)
    return hashes

@torch.no_grad()
def run(a):
    global OUT
    parent_out=OUT
    if a.smoke:OUT=OUT/'smoke'
    if a.memory_smoke:OUT=OUT/'memory_smoke'
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'records').mkdir(exist_ok=True);(OUT/'states').mkdir(exist_ok=True)
    atomic_json(OUT/'worker_pid.json',dict(pid=os.getpid()))
    assert torch.cuda.is_available(),'GPU required; no CPU fallback'
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    updates=2 if a.memory_smoke else 8 if a.smoke else 512
    games=1 if a.memory_smoke else 2 if a.smoke else a.games
    # Independent stream sets from the earlier tuning/comparison screens.
    jobs=[dict(id=f'{op}_p{seat+1}_{i:05d}',opponent=op,seat=seat,game=i,
        seed=18180500+i+100003*seat+10000019*j) for j,op in enumerate(a.opponents) for seat in (0,1) for i in range(games)]
    identity=dict(recipe=RECIPE,updates=updates,games=games,opponents=a.opponents,
        controls='hybrid152k independent 4096 rollouts/action, fixed unit coefficient',
        sources=source_receipt(),smoke=a.smoke,memory_smoke=a.memory_smoke)
    manifest=OUT/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==identity,'Changed experiment; do not mix results'
    else:atomic_json(manifest,identity)
    publish(jobs);log(kind='loading',planned=len(jobs))
    d,t,c=game55('cuda');x=torch.ones(1,len(d),device='cuda')/len(d)
    hybrid=Opponent55(path='artifacts/reference_hybrid152k/average_policy')
    opponents={('H152',seat):FixedOpponent(hybrid=hybrid) for seat in (0,1)};stores=[]
    if 'D1N006' in a.opponents:
        ident=json.loads((BASE/'manifest.json').read_text())['identity']
        log(kind='loading_frozen_attacker',detail='D1(N006), not a fresh attacker against GSG')
        bank=load_bank(BASE/'opening',ident);model=make_agent('N006',d,t,c,{}).search
        for seat in (0,1):
            store=CachedAttackerStore(seat,dict(**ident,seat=seat));stores.append(store)
            pop=BlockPopulation(model,seat,512,8,seed=ident['seed'],batch=4,store=store,opening_bank=bank,
                log=lambda **kw:log(**(kw|dict(kind='frozen_attacker_query'))))
            opponents['D1N006',seat]=FixedOpponent(attacker=BlockD1(pop))
    options=dict(RECIPE)
    if a.smoke:options.update(selection_updates=4,growth_ratio=.05,passes=1)
    search=GSGSearch(d,t,log=log,**options)
    def controller(job):
        return HybridRolloutControls(hybrid,t,counts=(16 if a.smoke else 4096,),
            seed=job['seed']+810018,action_chunk=32,inference_rows=16384)
    pending=[j for j in jobs if not (OUT/'states'/(j['id']+'.pt')).exists() and not (OUT/'records'/(j['id']+'.json')).exists()]
    if pending:
        source=OUT/'opening_topology.json'
        topology_source=parent_out/'opening_topology.json' if a.memory_smoke else source
        previous=json.loads(topology_source.read_text()) if topology_source.exists() else None
        frozen=previous['extensions'] if previous else None
        e,cx,cy,m,metrics=search.prepare(-1,0,x,x,extensions=frozen)
        if previous:
            metrics['stages']=previous['stages']
            metrics['topology_reused']=True
        atomic_json(source,metrics)
        states={j['id']:initial_state(d,j['seat'],j['seed'],updates) for j in pending}
        requests={}
        for job in pending:requests.setdefault(states[job['id']]['opening_draw'],[]).append(job)
        def consume(it,these,p,b):
            rows=BlockRows(e.tree,p,b,m,d,t,x,x,raw_beliefs=True)
            for job in these:
                log(kind='opening_trajectory',update=it,updates=updates,**job)
                state=play_block(d,t,rows,opponents[job['opponent'],job['seat']],states[job['id']],controller(job))
                state['opening_edges']=metrics['edges'];state['opening_depth']=metrics['depth']
                save_state(OUT/'states'/(job['id']+'.pt'),state)
                if state['done']:record(job,state);publish(jobs)
            del rows
        log(kind='opening_final',edges=e.tree.e,updates=updates,requested_streams=len(pending))
        e.stream(cx,cy,updates,requests,consume,log=log,raw_beliefs=True)
        del e,states;gc.collect();torch.cuda.empty_cache()
        log(kind='opening_complete',edges=metrics['edges'],saved_streams=len(jobs))
        if a.memory_smoke:
            for store in stores:store.close()
            log(kind='complete',gate='full topology plus streamed scoring and frozen attacker',
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
            return
    for game in range(games):
        for op in a.opponents:
            for seat in (0,1):
                job=next(j for j in jobs if j['game']==game and j['opponent']==op and j['seat']==seat)
                dest=OUT/'records'/(job['id']+'.json')
                if dest.exists():continue
                if (OUT/'PAUSE').exists():log(kind='paused');return
                path=OUT/'states'/(job['id']+'.pt');state=torch.load(path,map_location='cpu',weights_only=False)
                log(kind='trajectory_start',**job)
                def progress(**kw):log(**(job|kw))
                search.log=progress
                started=time.perf_counter()
                state=finish_game(search,opponents[op,seat],state,updates,controller(job),progress,
                    checkpoint=lambda s:save_state(path,s))
                state['suffix_seconds']=time.perf_counter()-started;record(job,state)
                r=publish(jobs);log(kind='trajectory_complete',completed=r['completed'],total=r['total'],**job)
                gc.collect();torch.cuda.empty_cache()
    for store in stores:store.close()
    result=publish(jobs);log(kind='complete',completed=result['completed'],total=result['total'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--games',type=int,default=64)
    p.add_argument('--opponents',nargs='+',default=['H152','D1N006']);p.add_argument('--smoke',action='store_true')
    p.add_argument('--memory-smoke',action='store_true')
    p.add_argument('--launch',action='store_true');a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        pidfile=OUT/'worker_pid.json'
        if pidfile.exists():
            previous=json.loads(pidfile.read_text())['pid']
            path=Path(f'/proc/{previous}/cmdline')
            if path.exists() and b'run_pbs_gsg.py' in path.read_bytes():
                raise RuntimeError(f'GSG worker {previous} already exists')
        with (OUT/'worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'--games',str(a.games),'--opponents',*a.opponents],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(OUT/'worker_pid.json',dict(pid=child.pid));print(json.dumps(dict(pid=child.pid)))
    else:
        try:run(a)
        except Exception:log(kind='failed',error=traceback.format_exc());raise
