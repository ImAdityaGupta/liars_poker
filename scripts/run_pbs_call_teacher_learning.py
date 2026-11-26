"""Finite learning sequence: fresh query PBSs, fixed deeper CALL teachers.

The teacher is independent of the fitted value network and the evaluation
opponent. This learns a reusable approximation to deeper local search; it is
not a claim of monotonic full-game equilibrium improvement.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,hashlib,json,shutil,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_call_teacher_research import CallResidualSearch,CallTeacher,label_frontiers,frontier_weights,append_report
from scripts.pbs_broad_collection import collect
from scripts.pbs_protected_supervision import ProtectedCapture,ProtectedReplay,summary
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.probe_pbs_protected_supervision import scores
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import atomic_json,save


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available(),'Research requires CUDA'
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    prep=Path(a.preparation);source=torch.load(prep/'call_compact.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda');net=make_model(d,t,c,source['model_config'],source['model']).eval()
    opt=torch.optim.Adam(net.parameters(),lr=1e-4);opt.load_state_dict(source['optimizer'])
    replay=ProtectedReplay(capacity=200000,seed=a.seed)
    initial=torch.load(prep/'targets.pt',map_location='cpu',weights_only=False)
    replay.load_state_dict(initial['replay']);del initial
    tune=Path(a.tuning);tuning=json.loads(tune.read_text()).get('chosen',{}) if tune.exists() else {}
    active=dict(round=0,training_seconds=0.,evaluation_seconds=0.,targets=len(replay.data['last']))
    history=[];evaluations=[];pending=None;checkpoint=out/'checkpoint.pt'
    config=dict(**vars(a),model_config=net.config(),inputs=net.input_size,batch_tuning=tuning,metric='Fixed hybrid152k opponent, not exploitability',
        initial_model_sha256=hashlib.sha256((prep/'call_compact.pt').read_bytes()).hexdigest(),
        source='Only deeper CALL-teacher labels; ordinary bootstrap labels saved but excluded from fitting',
        search='Four-ply opening; two-ply above20 remaining raises; four-ply at13-20; terminal at<=12',
        teacher='Four free plies everywhere; terminal at<=12;512 CFR+ updates; no value network',
        sampling='Linear private pre-update iterate; average-policy handoff; exploration .25 in collection',
        fit='Persistent Adam1e-4; CALL residual;65/25/10 nonterminal-ply4/later/terminal;whole-history validation',
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in [__file__,
            'scripts/pbs_call_teacher_research.py','scripts/pbs_broad_avg.py','scripts/pbs_representation_runtime.py',
            'scripts/pbs_call_depth.py','scripts/pbs55_weighted_learning.py']})
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        for k in ('seed','episodes','updates','opening_updates','teacher_seconds','teacher_updates','initial_model_sha256'):
            assert state['config'][k]==config[k],('Changed resume setting',k)
        net.load_state_dict(state['model'],strict=False);opt.load_state_dict(state['optimizer'])
        replay.load_state_dict(state['replay']);active=state['active'];history=state['history'];evaluations=state['evaluations'];pending=state['pending']
        del state
    atomic_json(out/'config.json',config)
    def log(**kw):
        event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    def persist():
        save(checkpoint,dict(config=config,model=compact_state(net),optimizer=opt.state_dict(),replay=replay.state_dict(),
                            active=active,history=history,evaluations=evaluations,pending=pending))
        atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations))
    def search(capture=None):
        return CallResidualSearch(d,t,net,capture=capture,refresh=4,batches=(8,16,64),adaptive=True,
                                  opening_updates=a.opening_updates,deep_updates=a.updates,batch_tuning=tuning)
    if a.verify_resume:
        assert checkpoint.exists() and replay.data is not None and opt.state
        log(kind='resume_verified',replay_rows=len(replay.data['last']));return
    def assess(games):
        folder=out/f'eval_r{active["round"]:04d}';folder.mkdir(exist_ok=True);path=folder/'games.json'
        tick=time.perf_counter();engine=search();op=None;provider=None
        rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state()
        try:
            if path.exists():record=json.loads(path.read_text())
            else:
                op=Opponent55(path='artifacts/reference_hybrid152k/average_policy');op.tag='hybrid152k'
                seed=a.seed+5000003*active['round']
                provider=HybridRolloutControls(op,t,counts=(1024,4096),seed=seed+500000003,action_chunk=256,inference_rows=65536)
                log(kind='evaluation_start',total_per_seat=games)
                def partial(v):
                    atomic_json(folder/'partial.json',v)
                    atomic_json(out/'evaluation_progress.json',dict(round=active['round'],**assessment(v,[1.,1.])))
                record=evaluate_claim_order(engine,op,games,log,updates=a.updates,seed=seed,
                    control_provider=provider,cohort_size=32,cohort_callback=partial)
                atomic_json(path,record)
            result=assessment(record,[1.,1.]);result.update(round=active['round'],training_seconds=active['training_seconds'],cumulative_targets=active['targets'])
            evaluations.append(result);active['evaluation_seconds']+=time.perf_counter()-tick
            atomic_json(folder/'result.json',result);atomic_json(out/'evaluation_progress.json',result)
            z=result['unit_4096'];p=z['per_seat'];ci=z['seat_ci95']
            if not a.smoke:append_report(f"CALL-teacher learner round **{active['round']}**: P1 **{p[0]:.3f}% [{ci[0][0]:.3f}, {ci[0][1]:.3f}]**; P2 **{p[1]:.3f}% [{ci[1][0]:.3f}, {ci[1][1]:.3f}]**, against hybrid152k. {games} independent public trajectories/seat, exact hand integration, independent rollout action controls, fixed coefficient1. Runtime {record['seconds']/60:.1f}min. Not exploitability.")
            log(kind='evaluation_complete',result=result)
        finally:
            engine.clear();del engine,op,provider;gc.collect();torch.cuda.empty_cache()
            torch.set_rng_state(rng);torch.cuda.set_rng_state(cuda_rng)
        persist()
    persist();log(kind='started',config=config)
    while True:
        if (out/'PAUSE').exists():persist();log(kind='paused');return
        if shutil.disk_usage(out).free<8*2**30:persist();log(kind='disk_guard');return
        if pending is None and active['round']:
            if active['round'] in (1,a.max_rounds) and not any(z['round']==active['round'] for z in evaluations):
                assess(4 if a.smoke else 64 if active['round']==1 else 128)
            if active['round']>=a.max_rounds:log(kind='complete');return
        r=active['round']+1
        if pending is None:
            torch.manual_seed(a.seed+7919*r);tick=time.perf_counter()
            cap=ProtectedCapture(d.device,a.seed+1009*r,capacity=16000,captures=2 if a.smoke else 16)
            engine=search(cap);log(kind='collection_start',collecting_round=r,episodes=a.episodes)
            ordinary,col=collect(engine,a.episodes,a.updates,log,opening_updates=a.opening_updates)
            queries=cap.finish();cap.enabled=False;engine.clear();del engine;gc.collect();torch.cuda.empty_cache()
            assert queries is not None and bool((queries['query_ply'][queries['stratum']==0]==4).all())
            pending=dict(round=r,collection=col,capture=summary(queries),queries=queries,stage='teacher',seconds=time.perf_counter()-tick)
            save(out/f'capture_r{r:04d}.pt',dict(round=r,ordinary=ordinary,queries=queries,collection=col))
            del ordinary,queries,cap;persist();log(kind='collection_saved',capture=pending['capture'])
        if pending['stage']=='teacher':
            tick=time.perf_counter();teacher=CallTeacher(d,t,a.teacher_updates,terminal_updates=a.teacher_updates)
            log(kind='teacher_start',collecting_round=r,teacher_seconds=a.teacher_seconds)
            labels,stats=label_frontiers(teacher,pending['queries'],log,seconds=a.teacher_seconds,max_rows=4096,seed=a.seed+9007*r)
            teacher.clear();del teacher;gc.collect();torch.cuda.empty_cache()
            assert labels is not None
            replay.add(labels,r,1);save(out/f'targets_r{r:04d}.pt',dict(round=r,labels=labels,stats=stats))
            pending.update(stage='fit',teacher=stats,seconds=pending['seconds']+time.perf_counter()-tick)
            pending.pop('queries');del labels;persist();log(kind='teacher_saved',teacher=stats)
        torch.manual_seed(a.seed+500009*r);tick=time.perf_counter();before=scores(net,replay.data)
        fit=fit_weighted(net,opt,[replay.data],steps=a.fit_steps,batch=1024,lr=1e-4,
            sampling_weights=frontier_weights(replay.data),validation_mask=replay.data['validation'],diagnostics=True,
            fresh_mask=replay.data['birth']==r,check_every=50 if a.smoke else 200,log=log)
        after=scores(net,replay.data);active['round']=r
        active['training_seconds']+=pending['seconds']+time.perf_counter()-tick;active['targets']+=pending['teacher']['rows']
        record=dict(round=r,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
            collection=pending['collection'],capture=pending['capture'],teacher=pending['teacher'],
            fit=fit,before=before,after=after,replay_rows=len(replay.data['last']))
        history.append(record);save(out/f'model_r{r:04d}.pt',dict(model=compact_state(net),model_config=net.config(),round=r,config=config))
        pending=None;persist();log(kind='round_complete',**record)
        if not a.smoke:
            append_report(f"CALL-teacher learning round **{r}** completed. Training time this sequence {active['training_seconds']/60:.1f}min; replay {len(replay.data['last']):,} labelled PBSs. "
                f"New teacher labels {record['teacher']['rows']}; held-out weighted RMSE {fit['initial_rmse']['all']:.5f} → {fit['rmse']['all']:.5f}, selected fitting update {fit['selected_step']}. "
                "Targets are fixed deeper-CALL solves on newly encountered PBSs. Ordinary bootstrapped collection values are retained for inspection but excluded from fitting.\n\n"
                f"Teacher allocations: `{json.dumps(record['teacher']['allocations'])}`.")


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--preparation',default='artifacts/pbs_call_teacher_20261115/preparation')
    p.add_argument('--tuning',default='artifacts/pbs_call_teacher_20261115/tuning/batch_tuning.json')
    p.add_argument('--max-rounds',type=int,default=3);p.add_argument('--episodes',type=int,default=1024)
    p.add_argument('--updates',type=int,default=512);p.add_argument('--opening-updates',type=int,default=512)
    p.add_argument('--teacher-updates',type=int,default=512);p.add_argument('--teacher-seconds',type=float,default=1200)
    p.add_argument('--fit-steps',type=int,default=8000);p.add_argument('--seed',type=int,default=151626)
    p.add_argument('--smoke',action='store_true');p.add_argument('--verify-resume',action='store_true');a=p.parse_args()
    if a.smoke:
        a.max_rounds=1;a.episodes=32;a.updates=8;a.opening_updates=8;a.teacher_updates=16;a.teacher_seconds=20;a.fit_steps=100
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        err=dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'failed.json',err);atomic_json(out/'status.json',err);raise
