"""Indefinite, resumable fixed-seat PBS learning: adaptive depth or CFR-AVG."""
import os,sys,json,time,gc,shutil,traceback,argparse,fcntl
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatSearch
from scripts.pbs_adaptive_seat import AdaptiveSearch
from scripts.pbs_seat_collection import collect
from scripts.pbs55_query_learning import Replay,QueryCapture,FIELDS,label_queries,subset
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_budget_precision import summarize_pools,pool_seeds
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=(out.parent/'pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=SeatValue(d,t,c).cuda().eval();opt=torch.optim.Adam(net.parameters(),lr=1e-4)
    replay=Replay();checkpoint=out/'checkpoint.pt'
    state=torch.load(checkpoint if checkpoint.exists() else a.initial,map_location='cpu',weights_only=False)
    net.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);replay.load_state_dict(state['replay'])
    active=state.get('active',dict(round=0,targets=0,query_targets=0,training_seconds=0.,evaluation_seconds=0.))
    history=state.get('history',[]);evaluations=state.get('evaluations',[]);pending=state.get('pending')
    episodes=state.get('episodes',2048);del state
    measured=json.loads(Path(a.tuning).read_text())['rows'];method='current' if a.arm=='A' else 'average'
    batches=[]
    for last in (8,30,52):
        rows=[r for r in measured if r.get('method')==method and r.get('last')==last and not r.get('oom') and r['peak_gib']<24]
        best=min(r['ms_root_update'] for r in rows)
        batches.append(min(r['batch'] for r in rows if r['ms_root_update']<=1.05*best))
    config=dict(**vars(a),architecture='fixed P1/P2; actor one-hot; no square roots; fresh exact CALL + cached residual',
        inputs=net.input_size,ordinary_updates=1024,opening_updates=2048 if a.arm=='B' else a.root_updates,
        evaluation_updates=4096,batches=batches,replay_capacity=200000,fit_steps=16000,
        fit_lr=1e-4,query_fraction=.35,old_refresh_fraction=.1,indefinite=True,
        target='final average local policy at average-belief leaves' if a.arm=='B' else 'linear average of current-iterate root values',
        sampling='linear private current iterate; average-belief handoff' if a.arm=='B' else 'linear private current iterate; current-belief handoff',
        eval_schedule='128 per seat after45 training minutes;256 per seat every2 training hours; independent pools; fixed hybrid74k only',
        storage='rolling resumable checkpoint; model each round; compact logs and evaluation pools; roots retained in bounded replay')
    atomic_json(out/'config.json',config)
    def log(**kw):
        event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    def persist():
        save(checkpoint,dict(model=net.state_dict(),optimizer=opt.state_dict(),replay=replay.state_dict(),
            active=active,history=history,evaluations=evaluations,pending=pending,episodes=episodes,config=config))
        atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations))
    def search(capture=None):
        kw=dict(refresh=a.refresh,capture=capture,batches=batches,adaptive=True)
        if a.arm=='A':return AdaptiveSearch(d,t,net,root_updates=a.root_updates,deep_updates=a.deep_updates,**kw)
        return SeatSearch(d,t,net,method='average',**kw)
    coeff=json.loads(Path(a.coefficients).read_text())['coefficients']
    def assess(label,pools):
        if any(e['label']==label for e in evaluations):return
        engine=search();opponent=Opponent55(path=a.opponent);folder=out/f'eval_r{active["round"]:04d}_{label}';folder.mkdir(exist_ok=True)
        rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();rows=[];begin=time.perf_counter()
        # A's large opening is solved once for the entire scheduled evaluation.
        pool_games=128*pools if a.arm=='A' else 128
        seeds=pool_seeds(a.seed+1400000000+active['round']*300000037,1 if a.arm=='A' else pools)
        try:
            log(kind='evaluation_start',label=label,total_per_seat=128*pools)
            for i,seed in enumerate(seeds):
                path=folder/f'pool_{i:03d}.json'
                if path.exists():r=json.loads(path.read_text())
                else:
                    r=evaluate_claim_order(engine,opponent,pool_games,log,updates=4096,seed=seed,coefficients=coeff,cohort_size=128)
                    r.update(model_round=active['round']);atomic_json(path,r)
                assert r['complete'] and r['seed']==seed and r['model_round']==active['round']
                rows.append(r);engine.clear()
                record=summarize_pools({4096:rows},coeff)['evaluations'][0]
                record.update(round=active['round'],label=label,training_seconds=active['training_seconds'],
                    cumulative_targets=active['targets'],metric='P1/P2 wins vs frozen hybrid74k, NOT exploitability',
                    opening_updates=a.root_updates if a.arm=='A' else 4096,opening_depth=4 if a.arm=='A' else 2)
                atomic_json(out/'evaluation_progress.json',record)
                log(kind='evaluation_pool',completed_per_seat=pool_games*len(rows),total_per_seat=128*pools,result=record)
            evaluations.append(record);active['evaluation_seconds']+=time.perf_counter()-begin
            atomic_json(folder/'result.json',record)
        finally:
            engine.clear();del engine,opponent;gc.collect();torch.cuda.empty_cache();torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
        persist();log(kind='evaluation_complete',result=record)
    persist();log(kind='started',arm=a.arm,batches=batches)
    while True:
        if (out/'PAUSE').exists():persist();log(kind='paused');return
        if shutil.disk_usage(out).free<8*2**30:persist();log(kind='disk_guard');return
        if not pending:
            if active['training_seconds']>=2700 and not any(e['label']=='early' for e in evaluations):assess('early',1);continue
            due=int(active['training_seconds']//7200)
            if due and not any(e['label']==f'check{due}' for e in evaluations):assess(f'check{due}',2);continue
        r=active['round']+1;torch.manual_seed(a.seed+1009*r)
        if pending is None:
            begin=time.perf_counter();capture=QueryCapture(d.device,a.seed+7919*r);engine=search(capture)
            log(kind='collection_start',collecting_round=r,episodes=episodes)
            fresh,col=collect(engine,episodes,1024,log,opening_updates=2048)
            fresh=subset(fresh,fresh['last']<68);col['targets']=len(fresh['last']);replay.add(fresh,r,0)
            queries=capture.finish();capture.enabled=False;engine.clear()
            labels,qstats=label_queries(engine,queries,log,.35*col['seconds'],updates=1024,seed=a.seed+r)
            if labels is not None:replay.add(labels[0],r,1)
            old=replay.refresh_candidates(r,1024,include_validation=True)
            refreshed,refresh_stats=label_queries(engine,old,log,.10*col['seconds'],max_rows=1024,seed=a.seed+100+r)
            if refreshed is not None:replay.update(old['replay_index'][refreshed[1]],refreshed[0],r)
            qstats.update(old_refresh=refresh_stats,captured=capture.seen)
            pending=dict(round=r,collection=col,teacher=qstats,seconds=time.perf_counter()-begin)
            engine.clear();del engine,capture,queries,labels,refreshed,fresh;gc.collect();torch.cuda.empty_cache()
            persist();log(kind='collection_saved',collecting_round=r)
        begin=time.perf_counter()
        # A restart after the collection checkpoint reproduces the fitting RNG.
        torch.manual_seed(a.seed+500009*r)
        fit=fit_weighted(net,opt,[{k:replay.data[k] for k in FIELDS}],steps=16000,lr=1e-4,
            sampling_weights=replay.weights(r),validation_mask=replay.data['validation'],
            diagnostics=True,fresh_mask=replay.data['birth']==r,log=log)
        active['round']=r;active['training_seconds']+=pending['seconds']+time.perf_counter()-begin
        active['targets']+=pending['collection']['targets']+pending['teacher']['roots'];active['query_targets']+=pending['teacher']['roots']
        record=dict(round=r,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
            collection=pending['collection'],teacher=pending['teacher'],fit=fit,replay_rows=len(replay.data['last']))
        history.append(record);save(out/f'round{r:04d}.pt',dict(model=net.state_dict(),round=r,architecture='fixed_seat_no_sqrt',config=config))
        episodes=min(4096,max(2048,512*round(episodes*1200/max(pending['collection']['seconds'],1)/512)))
        pending=None;persist();log(kind='round_complete',**record,next_episodes=episodes)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],required=True);p.add_argument('--out',required=True)
    p.add_argument('--initial',default='artifacts/pbs55_seat_common_20261110/initial.pt')
    p.add_argument('--tuning',default='artifacts/pbs55_seat_probe_20261110/results.json')
    p.add_argument('--coefficients',default='artifacts/pbs55_leaf_refresh_round49_20261107/config.json')
    p.add_argument('--opponent',default='artifacts/pbs55_20261105/reference74k_import/average_policy')
    p.add_argument('--root-updates',type=int,default=512);p.add_argument('--deep-updates',type=int,default=512)
    p.add_argument('--refresh',type=int,default=4);p.add_argument('--seed',type=int,default=8111003)
    a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
