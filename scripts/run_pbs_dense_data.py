"""Large ordinary-search data, short dense teachers, independently fitted student.

The collection teacher is immutable for a cycle. Public groups, pending PBSs,
both models, persistent Adam and random streams are checkpointed together.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, contextlib, copy, fcntl, gc, hashlib, json, shutil, sys, time, traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55, Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_representation import compact_state
from scripts.pbs_dense_collection import DenseDataSearch, OrdinaryReplay, new_collection, collect_large, counts
from scripts.pbs55_query_learning import subset
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import save, atomic_json


def set_zero_flag(net):
    layer=net.trunk[-1]
    net.zero_residual=not bool(torch.count_nonzero(layer.weight) or torch.count_nonzero(layer.bias))


@contextlib.contextmanager
def preserve_rng():
    cpu=torch.get_rng_state();gpu=torch.cuda.get_rng_state()
    try:yield
    finally:torch.set_rng_state(cpu);torch.cuda.set_rng_state(gpu)


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available(),'CUDA is required; never fall back to CPU'
    torch.set_num_threads(1);torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');student=HalfCallValue(d,t,c).eval();teacher=HalfCallValue(d,t,c).eval()
    optimizer=torch.optim.Adam(student.parameters(),lr=a.lr);replay=OrdinaryReplay(a.capacity,a.seed)
    active=dict(round=0,fits=0,targets=0,collection_seconds=0.,fit_seconds=0.,training_seconds=0.,evaluation_seconds=0.,last_fit_targets=0)
    history=[];evaluations=[];collection=None;accounted=0.;checkpoint=out/'checkpoint.pt'
    tuning_path=Path(a.tuning);tuning=json.loads(tuning_path.read_text())['chosen'] if tuning_path.exists() else {}
    config=dict(**vars(a),batch_tuning=tuning,model=student.config(),inputs=student.input_size,
        title='Large ordinary data / cheap dense solves',source_round=None,
        targets='Final averaged-policy values at ordinary visited PBSs; 2% independently refined at the same PBS',
        sampling='Linear pre-update private iterate; matching average-policy beliefs; whole retained blocks',
        depth='Four-ply opening; two-ply middle; four-ply at <=20 remaining raises; terminal at <=12',
        fitting='Uniform ordinary-PBS rows; posterior hand weights with 10% floor; public-history held-out fold',
        teacher='Frozen network for entire collection cycle; independent student fits during collection',
        evaluation='512 updates throughout, hybrid152k only as opponent/control; not exploitability')
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        for k in ('episodes','updates','opening_updates','terminal_updates','refine_updates','refine_fraction','capacity','seed','eval_updates'):
            assert state['config'][k]==config[k],('Changed resumable recipe',k)
        student.load_state_dict(state['model'],strict=False);teacher.load_state_dict(state['teacher_model'],strict=False)
        optimizer.load_state_dict(state['optimizer']);replay.load_state_dict(state['replay'])
        active=state['active'];history=state['history'];evaluations=state['evaluations']
        collection=state['collection'];accounted=state['accounted'];config['source_round']=state['config']['source_round']
        torch.set_rng_state(state['rng']);torch.cuda.set_rng_state(state['cuda_rng']);del state
    else:
        state=torch.load(a.source,map_location='cpu',weights_only=False)
        assert set(state['model'])==set(dict(student.named_parameters()))
        student.load_state_dict(state['model'],strict=False);optimizer.load_state_dict(state['optimizer'])
        teacher.load_state_dict(state['model'],strict=False);config['source_round']=state['active']['round']
        old=state['replay']['data'];old=subset(old,(old['source']==0)&(old['last']>=0)&(old['last']<68))
        old['teacher_updates']=torch.full_like(old['last'],state['config']['updates']);old['refined']=torch.zeros_like(old['last'],dtype=torch.bool)
        replay.add(old,0);del state,old
    set_zero_flag(student);set_zero_flag(teacher)
    for param in teacher.parameters():param.requires_grad_(False)
    atomic_json(out/'config.json',config)
    def report(text):
        if a.smoke:return
        path=Path(a.report);path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('a',encoding='utf8') as f:f.write('\n'+text+'\n')
    def log(**kw):
        event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    def persist():
        save(checkpoint,dict(model=compact_state(student),teacher_model=compact_state(teacher),optimizer=optimizer.state_dict(),
            replay=replay.state_dict(),active=active,history=history,evaluations=evaluations,collection=collection,
            accounted=accounted,config=config,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        overview=None if collection is None else {k:v for k,v in collection.items() if k not in ('pending','refine_rng')}
        if overview is not None:overview['pending_roots']=sum(len(p['x']) for ps in collection['pending'].values() for p in ps)
        atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations,collection=overview,replay=counts(replay.data)))
    def search(net,eval_mode=False):
        return DenseDataSearch(d,t,net,refresh=4,batches=(8,16,64),adaptive=True,batch_tuning=tuning,
            opening_updates=a.eval_updates if eval_mode else a.opening_updates,
            terminal_updates=a.eval_updates if eval_mode else a.terminal_updates,
            deep_updates=a.eval_updates if eval_mode else a.updates)
    def fit():
        tick=time.perf_counter();gc.collect();torch.cuda.empty_cache()
        log(kind='fit_start',replay_rows=len(replay.data['last']),fresh_since_fit=active['targets']-active['last_fit_targets'])
        # Never let optimizer sampling alter the collection's private randomness.
        with preserve_rng(),torch.enable_grad():
            torch.manual_seed(a.seed+100003*(active['fits']+1))
            result=fit_weighted(student,optimizer,[replay.data],steps=a.fit_steps,batch=1024,lr=a.lr,
                sampling_weights=replay.weights(),validation_mask=replay.data['validation'],diagnostics=True,
                fresh_mask=replay.data['birth']==active['round']+1,check_every=50 if a.smoke else 200,log=log)
        set_zero_flag(student);elapsed=time.perf_counter()-tick
        active['fit_seconds']+=elapsed;active['training_seconds']+=elapsed;active['fits']+=1;active['last_fit_targets']=active['targets']
        record=dict(round=active['round']+1,fit_id=active['fits'],training_seconds=active['training_seconds'],
            cumulative_targets=active['targets'],fit=result,replay_rows=len(replay.data['last']),replay=counts(replay.data),seconds=elapsed)
        history.append(record)
        save(out/f'model_f{active["fits"]:04d}.pt',dict(model=compact_state(student),config=config,fit_id=active['fits'],round=active['round']+1))
        log(kind='fit_complete',**record);persist()
        report(f"### Fit {active['fits']} (collection cycle {active['round']+1})\n\n"
               f"New PBSs: {active['targets']:,}; replay: {record['replay_rows']:,}. "
               f"Held-out weighted target RMSE {result['initial_rmse']['all']:.5f} → {result['rmse']['all']:.5f}; "
               f"selected step {result['selected_step']}. Fit {elapsed/60:.2f} min. "
               "These are prediction errors against the search teachers, not equilibrium errors.")
    def assess():
        folder=out/f'eval_f{active["fits"]:04d}';folder.mkdir(exist_ok=True)
        log(kind='evaluation_start',fit_id=active['fits'],updates=a.eval_updates,total_per_seat=a.eval_games)
        tick=time.perf_counter();engine=search(student,True)
        with preserve_rng():
            try:
                opponent=Opponent55(path='artifacts/reference_hybrid152k/average_policy');opponent.tag='hybrid152k'
                seed=a.seed+5000003*active['fits']
                provider=HybridRolloutControls(opponent,t,counts=(1024,4096),seed=seed+500000003,action_chunk=256,inference_rows=65536)
                def partial(v):
                    atomic_json(folder/'partial.json',v)
                    atomic_json(out/'evaluation_progress.json',dict(fit_id=active['fits'],**assessment(v,[1.,1.])))
                path=folder/'games.json'
                record=json.loads(path.read_text()) if path.exists() else evaluate_claim_order(engine,opponent,a.eval_games,log,
                    updates=a.eval_updates,seed=seed,control_provider=provider,cohort_size=32,cohort_callback=partial)
                atomic_json(path,record);result=assessment(record,[1.,1.])
                result.update(round=active['round'],fit_id=active['fits'],training_seconds=active['training_seconds'],cumulative_targets=active['targets'])
                evaluations.append(result);active['evaluation_seconds']+=time.perf_counter()-tick
                atomic_json(folder/'result.json',result);atomic_json(out/'evaluation_progress.json',result)
                seats=result['unit_4096'];p=seats['per_seat'];ci=seats['seat_ci95']
                report(f"### Evaluation of fit {active['fits']}\n\nP1 **{p[0]:.3f}% [{ci[0][0]:.3f}, {ci[0][1]:.3f}]**; "
                    f"P2 **{p[1]:.3f}% [{ci[1][0]:.3f}, {ci[1][1]:.3f}]** versus hybrid152k. "
                    f"{a.eval_games} independent public trajectories/seat; fixed unit rollout controls; {a.eval_updates} search updates. Not exploitability.")
                log(kind='evaluation_complete',result=result)
            finally:
                engine.clear();del engine;gc.collect();torch.cuda.empty_cache()
        persist()
    def maybe_evaluate():
        since=active['training_seconds']-(evaluations[-1]['training_seconds'] if evaluations else 0)
        minimum=max(a.eval_every_seconds,6*evaluations[-1]['seconds']) if evaluations else a.eval_every_seconds
        if active['fits'] and (not evaluations or evaluations[-1]['fit_id']!=active['fits']) and since>=minimum:assess()
    def on_group(labels):
        nonlocal accounted
        delta=collection['seconds']-accounted;accounted=collection['seconds']
        active['collection_seconds']+=delta;active['training_seconds']+=delta
        replay.add(labels,active['round']+1);active['targets']+=len(labels['last'])
        if active['targets']-active['last_fit_targets']>=a.fit_every:
            fit();maybe_evaluate()
    if a.verify_resume:
        assert history and replay.data is not None
        assert all(torch.isfinite(v).all() for v in compact_state(student).values())
        log(kind='resume_verified',replay_rows=len(replay.data['last']),optimizer_entries=len(optimizer.state));return
    persist();log(kind='started',config=config)
    while True:
        if (out/'PAUSE').exists():persist();log(kind='paused');return
        if shutil.disk_usage(out).free<8*2**30:persist();log(kind='disk_guard');return
        if a.max_rounds and active['round']>=a.max_rounds:
            if a.smoke and not evaluations:assess()
            persist();log(kind='complete');return
        if collection is None:
            teacher.load_state_dict(compact_state(student),strict=False);set_zero_flag(teacher)
            torch.manual_seed(a.seed+7919*(active['round']+1))
            collection=new_collection(a.seed+9001*(active['round']+1));accounted=0.
            persist();log(kind='collection_start',collecting_round=active['round']+1,episodes=a.episodes,updates=a.updates)
        engine=search(teacher)
        done=collect_large(engine,collection,episodes=a.episodes,updates=a.updates,opening_updates=a.opening_updates,
            refine_fraction=a.refine_fraction,refine_updates=a.refine_updates,on_group=on_group,checkpoint=persist,log=log,
            path_batch=a.path_batch,should_pause=lambda:(out/'PAUSE').exists() or shutil.disk_usage(out).free<8*2**30)
        engine.clear();del engine;gc.collect();torch.cuda.empty_cache()
        if not done:persist();log(kind='paused_or_disk_guard');return
        if active['targets']>active['last_fit_targets']:fit()
        active['round']+=1
        report(f"### Collection cycle {active['round']} complete\n\n"
            f"{a.episodes:,} initial trajectories; {collection['solved_rows']:,} nonterminal PBS labels, "
            f"{collection['refined_rows']:,} refined. Opening {collection['opening_seconds']/60:.2f} min; "
            f"all collection {collection['seconds']/60:.2f} min. "
            f"Fallbacks {collection['fallbacks']}; impossible joints filtered {collection['impossible_joint']}.")
        collection=None;accounted=0.;persist();log(kind='cycle_complete');maybe_evaluate()


def arguments():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--source',required=True)
    p.add_argument('--tuning',default='artifacts/pbs_dense_data_20261116/batch_tuning.json')
    p.add_argument('--report',default='docs/experiments/showdown_rank6/2026-11-16_16-30-00_5v5_large_ordinary_dense_data.md')
    p.add_argument('--episodes',type=int,default=65536);p.add_argument('--updates',type=int,default=16)
    p.add_argument('--opening-updates',type=int,default=512);p.add_argument('--terminal-updates',type=int,default=128)
    p.add_argument('--refine-updates',type=int,default=512);p.add_argument('--refine-fraction',type=float,default=.02)
    p.add_argument('--capacity',type=int,default=200000);p.add_argument('--path-batch',type=int,default=128)
    p.add_argument('--fit-every',type=int,default=8192);p.add_argument('--fit-steps',type=int,default=8000)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seed',type=int,default=161678)
    p.add_argument('--eval-games',type=int,default=64);p.add_argument('--eval-updates',type=int,default=512)
    p.add_argument('--eval-every-seconds',type=float,default=7200);p.add_argument('--max-rounds',type=int,default=0)
    p.add_argument('--smoke',action='store_true');p.add_argument('--verify-resume',action='store_true')
    a=p.parse_args()
    if a.smoke:
        a.episodes=64;a.updates=4;a.opening_updates=4;a.terminal_updates=4;a.refine_updates=8;a.refine_fraction=.25
        a.fit_every=8;a.fit_steps=20;a.eval_games=2;a.eval_updates=4;a.max_rounds=1;a.capacity=20000;a.eval_every_seconds=1e9
    return a

if __name__=='__main__':
    a=arguments()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        event=dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'failed.json',event);atomic_json(out/'status.json',event);raise
