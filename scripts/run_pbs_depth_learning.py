"""Cold, resumable broad/selective CFR-AVG learning; reference is never a reward."""
import os,sys,json,time,gc,shutil,traceback,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_broad_avg import BroadSearch
from scripts.pbs_broad_collection import collect
from scripts.pbs55_query_learning import Replay,QueryCapture,FIELDS,label_queries,subset
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs_broad_eval import evaluate_broad
from scripts.pbs_budget_precision import summarize_pools
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs30 import atomic_json,save


class DepthCapture(QueryCapture):
    def __init__(self,*args,history=False,**kw):super().__init__(*args,**kw);self.history=history
    def schedule(self,updates,refresh):
        count=(updates-1)//refresh+1
        ids=torch.randperm(count,generator=self.clock_generator)[:min(16,count)]
        return set((1+refresh*ids).tolist())
    def record(self,q):
        if q is not None:
            keys=('last','actor','x','y','query_kind')+(('history_lo','history_hi') if self.history else ())
            q={k:v for k,v in q.items() if k in keys}
        super().record(q)


class HistoryReplay(Replay):
    def add(self,records,round_number,source):
        from scripts.pbs18_block_learning import split_mask
        from scripts.pbs55_query_learning import concatenate
        n=len(records['last']);data={k:records[k].cpu().clone() for k in FIELDS+('history_lo','history_hi')}
        data.update(birth=torch.full((n,),round_number,dtype=torch.long),source=torch.full((n,),source,dtype=torch.long),
            priority=torch.rand(n,generator=self.generator),validation=split_mask(data))
        self.data=data if self.data is None else concatenate([self.data,data])
        if len(self.data['last'])>self.capacity:
            order=torch.argsort(self.data['birth'],stable=True);latest=order[-self.recent:];old=order[:-self.recent]
            old=old[torch.topk(self.data['priority'][old],self.capacity-len(latest)).indices]
            self.data=subset(self.data,torch.cat((old,latest)))
    def refresh_candidates(self,*args,**kw):
        q=super().refresh_candidates(*args,**kw)
        if q is not None:
            for k in ('history_lo','history_hi'):q[k]=self.data[k][q['replay_index']]
        return q


def main(a):
    import fcntl
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.set_float32_matmul_precision('high')
    torch.use_deterministic_algorithms(True)
    checkpoint=out/'checkpoint.pt';d,t,c=game55('cuda');model_config=dict(kind='augmented_density',baseline='call')
    net=make_model(d,t,c,model_config).eval();opt=torch.optim.Adam(net.parameters(),lr=a.lr)
    replay=(HistoryReplay if a.arm=='B' else Replay)(capacity=a.replay_capacity,recent=a.recent_rows)
    active=dict(round=0,targets=0,query_targets=0,training_seconds=0.,evaluation_seconds=0.)
    history=[];evaluations=[];pending=None;episodes=a.episodes
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['model_config']==model_config and state['config']['arm']==a.arm
        assert bool(state['config'].get('strong',False))==a.strong, 'Cannot change search recipe on resume'
        if a.strong:
            for key in ('opponent','opponent_tag','updates','opening_updates','eval_updates','episodes'):
                assert state['config'][key]==getattr(a,key), ('Resume configuration differs',key)
        net.load_state_dict(state['model'],strict=False);opt.load_state_dict(state['optimizer']);replay.load_state_dict(state['replay'])
        active=state['active'];history=state['history'];evaluations=state['evaluations'];pending=state['pending'];episodes=state['episodes'];del state
    config=dict(**vars(a),model_config=model_config,inputs=net.input_size,
        title=f'{a.arm} | '+('Broad' if a.arm=='A' else 'Selective')+' depth · cold CFR-AVG',
        description='Cold weights, Adam and replay. Shared four-ply opening; fresh CALL + residual; fixed P1/P2; modified CFR-AVG; refresh4. '+a.opponent_tag+' is evaluation opponent'+(' and expansion guide only.' if a.arm=='B' else ' only.'),
        target='final average local policy at average-belief leaves',sampling='linear private current iterate with matching average-belief handoff',
        ordinary_updates=a.updates,evaluation_updates=a.eval_updates,
        depth_schedule='4 opening; 2 when >20 raises; 3 at9–20; up to4 at<=8' if a.arm=='A' else '4 opening; complete2 plus budgeted2-ply extensions',
        query_fraction=.5,old_refresh_fraction=.1,indefinite=not a.smoke,
        update_schedule='4096 opening/early (<23), 2048 middle (23-47), 512 late (48+)' if a.strong else 'previous depth schedule',
        fixed_episodes=a.strong,
        storage=f'rolling checkpoint; 64 compact snapshot slots; {a.replay_capacity} replay rows; 3GiB free-space guard',
        eval_schedule=f'{a.eval_games} trajectories/seat after first fitted round; then training >=4x previous measured evaluation duration, minimum60min')
    atomic_json(out/'config.json',config)
    def log(**kw):
        e={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',e)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    def persist():
        save(checkpoint,dict(model=compact_state(net),model_config=model_config,optimizer=opt.state_dict(),replay=replay.state_dict(),
            active=active,history=history,evaluations=evaluations,pending=pending,episodes=episodes,config=config))
        atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations))
    def search(capture=None,evaluation=False):
        cls=BroadSearch;kw={}
        if a.arm=='B':
            from scripts.pbs_selective_search import SelectiveSearch
            cls=SelectiveSearch;kw=dict(proposal_path=a.opponent)
        if a.strong:
            from scripts.pbs_strong_search import StrongBroadSearch,StrongSelectiveSearch
            cls=StrongSelectiveSearch if a.arm=='B' else StrongBroadSearch
        engine=cls(d,t,net,refresh=4,capture=capture,batches=(8,32,128) if a.strong else (8,16,128),adaptive=True,
            opening_updates=a.opening_updates,deep_updates=a.deep_updates,chunk=16384,
            deep_batches={3:512,4:512} if a.strong else None,**kw)
        from scripts.pbs_opening_telemetry import recorder
        return recorder(engine,out,active['round'],'evaluation' if evaluation else 'collection',a.arm)
    coeff=json.loads(Path(a.coefficients).read_text())
    coefficients=coeff.get('coefficients',coeff)
    def assess():
        engine=search(evaluation=True);opponent=Opponent55(path=a.opponent)
        opponent.tag=a.opponent_tag
        folder=out/f'eval_r{active["round"]:04d}';folder.mkdir(exist_ok=True)
        rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state();begin=time.perf_counter()
        seed=a.eval_seed+active['round']*10000019;games=4 if a.smoke else a.eval_games
        try:
            log(kind='evaluation_start',total_per_seat=games)
            sampler=HybridRolloutControls(opponent,t,counts=(1024,),seed=seed+500000003,action_chunk=128,inference_rows=131072) if len(coefficients[0])==3 else None
            result=evaluate_broad(engine,opponent,games,log,updates=a.eval_updates,seed=seed,
                coefficients=coefficients,cohort_size=games,extra_controls=sampler)
            atomic_json(folder/'pool_000.json',result)
            record=summarize_pools({a.eval_updates:[result]},coefficients)['evaluations'][0]
            record.update(round=active['round'],label=f'round{active["round"]}',training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
                metric=f'Wins vs {a.opponent_tag}; NOT exploitability',opening_depth=4,opening_updates=a.opening_updates)
            evaluations.append(record);active['evaluation_seconds']+=time.perf_counter()-begin
            atomic_json(folder/'result.json',record);atomic_json(out/'evaluation_progress.json',record)
        finally:
            engine.clear();del engine,opponent;gc.collect();torch.cuda.empty_cache();torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
        persist();log(kind='evaluation_complete',result=record)
    if a.verify_resume:
        assert checkpoint.exists() and active['round']>0 and replay.data is not None
        assert opt.state, 'Adam state missing from resumable checkpoint'
        log(kind='resume_verified',replay_rows=len(replay.data['last']),optimizer_entries=len(opt.state));return
    persist();log(kind='started')
    while True:
        if (out/'PAUSE').exists():persist();log(kind='paused');return
        if shutil.disk_usage(out).free<3*2**30:persist();log(kind='disk_guard');return
        if pending is None and active['round']:
            last_eval=evaluations[-1]['training_seconds'] if evaluations else -1e20
            due=not evaluations or active['training_seconds']-last_eval>=max(3600,4*evaluations[-1]['seconds'])
            if due:assess()
            if a.smoke:log(kind='smoke_complete');return
        r=active['round']+1;torch.manual_seed(a.seed+1009*r)
        if pending is None:
            begin=time.perf_counter();capture=DepthCapture(d.device,a.seed+7919*r,history=a.arm=='B');engine=search(capture)
            log(kind='collection_start',collecting_round=r,episodes=episodes)
            fresh,col=collect(engine,episodes,a.updates,log,opening_updates=a.opening_updates)
            fresh=subset(fresh,fresh['last']<68);col['targets']=len(fresh['last']);replay.add(fresh,r,0)
            queries=capture.finish();capture.enabled=False;engine.clear()
            labels,qstats=label_queries(engine,queries,log,max(20,.5*col['seconds']),updates=a.updates,seed=a.seed+r)
            if labels is not None:replay.add(labels[0],r,1)
            old=replay.refresh_candidates(r,1024,include_validation=True)
            refreshed,refresh_stats=label_queries(engine,old,log,.10*col['seconds'],updates=a.updates,max_rows=1024,seed=a.seed+100+r)
            if refreshed is not None:replay.update(old['replay_index'][refreshed[1]],refreshed[0],r)
            qstats.update(old_refresh=refresh_stats,captured=capture.seen)
            pending=dict(round=r,collection=col,teacher=qstats,seconds=time.perf_counter()-begin)
            engine.clear();del engine,capture,queries,labels,refreshed,fresh;gc.collect();torch.cuda.empty_cache()
            persist();log(kind='collection_saved',collecting_round=r)
        begin=time.perf_counter();torch.manual_seed(a.seed+500009*r)
        fit=fit_weighted(net,opt,[{k:replay.data[k] for k in FIELDS}],steps=200 if a.smoke else 16000,lr=a.lr,
            sampling_weights=replay.weights(r),validation_mask=replay.data['validation'],diagnostics=True,
            fresh_mask=replay.data['birth']==r,log=log)
        active['round']=r;active['training_seconds']+=pending['seconds']+time.perf_counter()-begin
        active['targets']+=pending['collection']['targets']+pending['teacher']['roots'];active['query_targets']+=pending['teacher']['roots']
        record=dict(round=r,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
            collection=pending['collection'],teacher=pending['teacher'],fit=fit,replay_rows=len(replay.data['last']))
        history.append(record);save(out/f'model_slot{r%64:02d}.pt',dict(model=compact_state(net),model_config=model_config,round=r,config=config))
        if not a.smoke and not a.strong:episodes=min(8192,max(2048,512*round(episodes*900/max(pending['collection']['seconds'],1)/512)))
        pending=None;persist();log(kind='round_complete',**record,next_episodes=episodes)


def parse_args(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--arm',choices=['A','B'],required=True)
    p.add_argument('--coefficients',default='artifacts/pbs_depth_common_20261111/coefficients.json');p.add_argument('--opponent',required=True)
    p.add_argument('--episodes',type=int);p.add_argument('--updates',type=int)
    p.add_argument('--opening-updates',type=int);p.add_argument('--deep-updates',type=int,default=512)
    p.add_argument('--eval-updates',type=int);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--seed',type=int,default=8111117);p.add_argument('--eval-seed',type=int,default=9111117)
    p.add_argument('--smoke',action='store_true');p.add_argument('--strong',action='store_true')
    p.add_argument('--verify-resume',action='store_true');p.add_argument('--eval-games',type=int,default=128)
    p.add_argument('--opponent-tag');a=p.parse_args(argv)
    defaults=dict(episodes=(8192 if a.arm=='A' else 4096) if a.strong else 2048,
                  updates=4096 if a.strong else 1024,opening_updates=4096 if a.strong else 512,
                  eval_updates=4096 if a.strong else 1024,
                  opponent_tag='showdown_5v5_152000' if a.strong else 'showdown_5v5_74000')
    for key,value in defaults.items():
        if getattr(a,key) is None:setattr(a,key,value)
    a.replay_capacity=300000 if a.strong else 100000;a.recent_rows=a.replay_capacity//4
    assert all(getattr(a,key)>0 for key in ('episodes','updates','opening_updates','eval_updates','eval_games'))
    return a


if __name__=='__main__':
    a=parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
