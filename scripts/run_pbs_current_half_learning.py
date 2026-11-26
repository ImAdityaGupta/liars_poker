"""Resumable current-belief half-mixture residual learning, with controlled scores."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,hashlib,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_representation import compact_state
from scripts.pbs_baseline_learning import HalfQueryTeacher
from scripts.pbs_current_half_learning import CurrentHalfSearch
from scripts.pbs_broad_collection import collect
from scripts.pbs_protected_supervision import ProtectedCapture,ProtectedReplay,label_protected,summary
from scripts.pbs_diverse_supervision import label_diverse
from scripts.pbs55_query_learning import subset
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.probe_pbs_protected_supervision import scores
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.run_pbs_call_control_eval import assessment
from scripts.run_pbs30 import save,atomic_json

REPORT=Path('docs/experiments/showdown_rank6/2026-11-16_04-50-00_5v5_current_half_correction_overnight.md')


def append_report(text):
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    with REPORT.open('a',encoding='utf8') as f:f.write('\n'+text+'\n')


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'failed.json').exists():(out/'failed.json').rename(out/f'prior_failure_{int(time.time())}.json')
    torch.set_num_threads(1);torch.manual_seed(a.seed);torch.set_float32_matmul_precision('highest')
    torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c,offset='half').eval()
    # Zero correction makes the initial predictor exactly the half baseline.
    torch.nn.init.zeros_(net.trunk[-1].weight);torch.nn.init.zeros_(net.trunk[-1].bias)
    opt=torch.optim.Adam(net.parameters(),lr=a.lr);replay=ProtectedReplay(capacity=a.capacity,seed=a.seed)
    active=dict(round=0,targets=0,training_seconds=0.,evaluation_seconds=0.)
    history=[];evaluations=[];pending=None;checkpoint=out/'checkpoint.pt'
    tuning_path=out/'batch_tuning.json'
    tuning=json.loads(tuning_path.read_text()).get('chosen',{}) if tuning_path.exists() else {}
    config=dict(**vars(a),model_config=net.config(),inputs=net.input_size,
        title='Current-belief half-mixture + learned correction',opponent='hybrid152k',
        backup='ordinary current-belief conditional values times current counterfactual masses; no value finite difference',
        baseline_semantics='zero correction selects the half-mixture action at current beliefs, unlike the saved average-exact deterministic reference',
        query_sampler='breadth before revisiting public keys; 50/30/20 compute shares; current queried PBSs',
        depth_schedule='Four-ply opening; two-ply early/middle; four-ply at <=20 raises; terminal at <=12',
        teacher_schedule='1024-update two-ply above28 raises; four-ply at13-28; terminal512 at<=12',
        sampling='linear pre-update private iterate; average-policy belief handoff',
        precision='highest float32, deterministic reductions; centered CFR advantages',
        eval='fixed unit coefficient on independent hybrid rollout action controls,4096 samples; not exploitability',
        cold_start=True,zero_initial_correction=True,source='self-play only; no opponent proposal/targets',batch_tuning=tuning,
        source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
            [__file__,'scripts/pbs_current_half_learning.py','scripts/pbs_baseline_learning.py','scripts/pbs_broad_avg.py','scripts/pbs_simple_leaf_search.py',
             'scripts/pbs_half_call_baseline.py','scripts/pbs_protected_supervision.py','scripts/pbs69_claim_order_eval.py']})
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        for k in ('seed','updates','opening_updates','teacher_updates','episodes','capacity','smoke'):
            assert state['config'][k]==config[k],('Cannot change on resume',k)
        parameters=dict(net.named_parameters());assert set(state['model'])==set(parameters)
        net.load_state_dict(state['model'],strict=False);opt.load_state_dict(state['optimizer'])
        replay.load_state_dict(state['replay']);active=state['active'];history=state['history']
        evaluations=state['evaluations'];pending=state['pending'];del state
    atomic_json(out/'config.json',config)
    def zero_correction():
        layer=net.trunk[-1]
        return not bool(torch.count_nonzero(layer.weight) or torch.count_nonzero(layer.bias))
    net.zero_residual=zero_correction()
    def log(**kw):
        event={**active,**kw,'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    def persist():
        save(checkpoint,dict(model=compact_state(net),optimizer=opt.state_dict(),replay=replay.state_dict(),
            active=active,history=history,evaluations=evaluations,pending=pending,config=config))
        atomic_json(out/'summary.json',dict(config=config,active=active,training=history,evaluations=evaluations))
    def plot():
        if not a.smoke:
            with (out/'plot.log').open('a') as f:
                try:subprocess.run([sys.executable,'scripts/plot_pbs_current_half_learning.py','--out',str(out)],stdout=f,stderr=subprocess.STDOUT,timeout=60)
                except subprocess.TimeoutExpired:log(kind='plot_timeout')
            figure='../../figures/pbs_current_half_20261116.png'
            if Path('docs/figures/pbs_current_half_20261116.png').exists() and figure not in REPORT.read_text(encoding='utf8'):
                append_report('![Learning, controlled seat scores and supervision]('+figure+')')
    def search(capture=None,teacher=False):
        return CurrentHalfSearch(d,t,net,capture=capture,refresh=4,batches=(8,16,64),adaptive=True,
            opening_updates=a.opening_updates,deep_updates=a.updates,teacher=teacher,batch_tuning=tuning)
    def assess():
        folder=out/f'eval_r{active["round"]:04d}';folder.mkdir(exist_ok=True)
        path=folder/'games.json';saved_rng=torch.get_rng_state();saved_cuda=torch.cuda.get_rng_state()
        begin=time.perf_counter();engine=search();opponent=None;provider=None
        try:
            if path.exists():record=json.loads(path.read_text())
            else:
                opponent=Opponent55(path='artifacts/reference_hybrid152k/average_policy');opponent.tag='hybrid152k'
                seed=a.seed+5000003*active['round']
                provider=HybridRolloutControls(opponent,t,counts=(1024,4096),seed=seed+500000003,
                                              action_chunk=256,inference_rows=65536)
                log(kind='evaluation_start',total_per_seat=a.eval_games)
                def partial(v):
                    atomic_json(folder/'partial.json',v)
                    atomic_json(out/'evaluation_progress.json',dict(round=active['round'],**assessment(v,[1.,1.])))
                record=evaluate_claim_order(engine,opponent,a.eval_games,log,updates=a.updates,seed=seed,
                    control_provider=provider,cohort_size=32,cohort_callback=partial)
                atomic_json(path,record)
            result=assessment(record,[1.,1.]);result.update(round=active['round'],training_seconds=active['training_seconds'],
                cumulative_targets=active['targets'],coefficients_source='predeclared unit coefficients; no fitting on scoring data')
            evaluations.append(result);active['evaluation_seconds']+=time.perf_counter()-begin
            atomic_json(folder/'result.json',result);atomic_json(out/'evaluation_progress.json',result)
            value=result['unit_4096'];p=value['per_seat'];ci=value['seat_ci95']
            if not a.smoke:append_report(f"### Round {active['round']} evaluation — {time.strftime('%H:%M UTC',time.gmtime())}\n\n"
                f"P1 **{p[0]:.3f}% [{ci[0][0]:.3f}, {ci[0][1]:.3f}]**; P2 **{p[1]:.3f}% [{ci[1][0]:.3f}, {ci[1][1]:.3f}]** "
                f"against hybrid152k, {a.eval_games} trajectories/seat. Fixed unit action-control coefficient; "
                f"{record['seconds']/60:.1f} minutes. This is not exploitability.")
            log(kind='evaluation_complete',result=result)
        finally:
            engine.clear();del engine,opponent,provider;gc.collect();torch.cuda.empty_cache()
            torch.set_rng_state(saved_rng);torch.cuda.set_rng_state(saved_cuda)
        persist();plot()
    if a.verify_resume:
        assert active['round']>0 and replay.data is not None
        # Held-out selection can legitimately retain the cold model and its
        # empty Adam state. Resume must preserve that state, not invent steps.
        assert opt.state or history[-1]['fit']['selected_step']==0
        log(kind='resume_verified',replay_rows=len(replay.data['last']),optimizer_entries=len(opt.state));return
    persist();log(kind='started',config=config)
    if a.initial_eval and not evaluations:assess()
    while True:
        if (out/'PAUSE').exists():persist();log(kind='paused');return
        if shutil.disk_usage(out).free<5*2**30:persist();log(kind='disk_guard');return
        if pending is None and active['round']:
            due=not evaluations or active['round']==1 and evaluations[-1]['round']==0 or active['training_seconds']-evaluations[-1]['training_seconds']>=max(1800,6*evaluations[-1]['seconds'])
            if due:assess()
            if a.max_rounds and active['round']>=a.max_rounds:log(kind='complete');return
        r=active['round']+1
        if pending is None:
            torch.manual_seed(a.seed+7919*r);tick=time.perf_counter()
            cap=ProtectedCapture(d.device,a.seed+1009*r,capacity=16000,captures=4 if a.smoke else 16)
            engine=search(cap);log(kind='collection_start',collecting_round=r,episodes=a.episodes)
            fresh,col=collect(engine,a.episodes,a.updates,log,opening_updates=a.opening_updates)
            fresh=subset(fresh,(fresh['last']>=0)&(fresh['last']<68));queries=cap.finish()
            cap.enabled=False;engine.clear();del engine;gc.collect();torch.cuda.empty_cache()
            assert queries is not None and bool((queries['query_ply'][queries['stratum']==0]==4).all())
            replay.add(fresh,r,0)
            pending=dict(round=r,collection=col,ordinary_rows=len(fresh['last']),queries=queries,
                capture=summary(queries),seconds=time.perf_counter()-tick,stage='teacher')
            save(out/'latest_capture.pt',dict(round=r,ordinary=fresh,queries=queries,collection=col))
            del fresh,queries,cap;persist();log(kind='collection_saved',capture=pending['capture'])
        if pending['stage']=='teacher':
            torch.manual_seed(a.seed+9001*r);tick=time.perf_counter();engine=search(teacher=True)
            teacher=HalfQueryTeacher(engine,a.teacher_updates,16 if a.smoke else 512)
            budget=a.teacher_seconds if a.smoke else min(a.teacher_seconds,max(120,.5*pending['collection']['seconds']))
            log(kind='teacher_start',teacher_seconds=budget,collecting_round=r)
            labels,stats=label_diverse(teacher,pending['queries'],log,seconds=budget,
                max_rows=a.max_labels,seed=a.seed+9007*r,first_wave=2,max_batch=8)
            teacher.clear();del engine,teacher;gc.collect();torch.cuda.empty_cache()
            if labels is None:raise RuntimeError('No query supervision generated')
            replay.add(labels,r,1);save(out/'latest_queries.pt',dict(round=r,queries=labels,stats=stats))
            pending.update(stage='fit',teacher=stats,seconds=pending['seconds']+time.perf_counter()-tick)
            pending.pop('queries');del labels;persist();log(kind='teacher_saved',teacher=stats)
        torch.manual_seed(a.seed+500009*r);tick=time.perf_counter()
        before=scores(net,replay.data)
        fit=fit_weighted(net,opt,[replay.data],steps=a.fit_steps,batch=1024,lr=a.lr,
            sampling_weights=replay.weights(),validation_mask=replay.data['validation'],diagnostics=True,
            fresh_mask=replay.data['birth']==r,check_every=50 if a.smoke else 200,log=log)
        after=scores(net,replay.data)
        net.zero_residual=zero_correction()
        active['round']=r;active['training_seconds']+=pending['seconds']+time.perf_counter()-tick
        active['targets']+=pending['ordinary_rows']+pending['teacher']['rows']
        record=dict(round=r,training_seconds=active['training_seconds'],cumulative_targets=active['targets'],
            collection=pending['collection'],capture=pending['capture'],teacher=pending['teacher'],
            fit=fit,before=before,after=after,replay_rows=len(replay.data['last']))
        history.append(record);save(out/f'model_r{r:04d}.pt',dict(model=compact_state(net),model_config=net.config(),round=r,config=config))
        pending=None;persist();log(kind='round_complete',**record)
        if not a.smoke:
            append_report(f"### Learning round {r} — {time.strftime('%H:%M UTC',time.gmtime())}\n\n"
                f"Cumulative training {active['training_seconds']/3600:.2f} h; replay {record['replay_rows']:,} PBSs. "
                f"Protected query labels this round: {record['teacher']['rows']:,}. Held-out weighted RMSE "
                f"{fit['initial_rmse']['all']:.5f} → {fit['rmse']['all']:.5f}; selected fitting step {fit['selected_step']}. "
                "Prediction error is against current search teachers, not ground truth.\n\n"
                f"Query provenance: `{json.dumps(record['capture'])}`. Detailed per-seat/source metrics are in `summary.json`.")
        plot()


def arguments():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--smoke',action='store_true')
    p.add_argument('--verify-resume',action='store_true');p.add_argument('--max-rounds',type=int,default=0)
    p.add_argument('--episodes',type=int,default=4096);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--opening-updates',type=int,default=512);p.add_argument('--teacher-updates',type=int,default=1024)
    p.add_argument('--teacher-seconds',type=float,default=900);p.add_argument('--max-labels',type=int,default=4096)
    p.add_argument('--fit-steps',type=int,default=16000);p.add_argument('--capacity',type=int,default=200000)
    p.add_argument('--eval-games',type=int,default=64);p.add_argument('--seed',type=int,default=161650)
    p.add_argument('--initial-eval',action='store_true')
    p.add_argument('--lr',type=float,default=1e-4);a=p.parse_args()
    if a.smoke:
        a.episodes=32;a.updates=16;a.opening_updates=16;a.teacher_updates=16
        a.teacher_seconds=30;a.max_labels=128;a.fit_steps=100;a.eval_games=4;a.max_rounds=1;a.capacity=10000
    return a


if __name__=='__main__':
    a=arguments()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        e=dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'failed.json',e);atomic_json(out/'status.json',e);raise
