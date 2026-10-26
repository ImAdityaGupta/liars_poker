"""Fresh D8M-style neural suffix CFR+ behind immutable M10/R06 prefixes."""
import argparse,copy,json,math,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from liars_poker.training.cfr_plus_69 import make_trainer
from liars_poker.training.average_policy_refit import atomic_json,append_jsonl,utc,publish_online
from liars_poker.training.frozen_prefix import FrozenMRPrefix, FrozenMPrefix
from liars_poker.algo.action_value_baseline import ActionValueReplay,ActionValueFitter
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.regret_lr_controller import AdaptiveRegretLRController
from liars_poker.algo.traversal_batch_controller import TraversalBatchController
from liars_poker.serialization import save_policy
from scripts.run_cfr_plus_69_sparse_adaptive import save_checkpoint,install_q
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.evaluate_cfr69_neural_suffix import evaluate


def recipe(seed=202610259,capacity=8_000_000,batch=4096):
    return dict(seed=seed,regret_batch_size=4096,regret_train_steps=120,strategy_train_steps=30,
        regret_buffer_capacity=capacity,strategy_buffer_capacity=capacity,
        traversal_batch_size=batch,action_schedule=[69,8,8],regret_record_weighting='unit',
        call_averaging=False,q_record_limit_per_layer=128,checkpoint_format='zstd',
        regret_fixed_lr=3e-4,edge_target=8_000_000)


def attach(trainer,b,m,r=None,prefix_mode='both'):
    engine=BatchedOpeningRollout(str(b),'cuda')
    trainer.frozen_prefix=(FrozenMPrefix(m,engine.hand_features) if prefix_mode=='p1'
                           else FrozenMRPrefix(m,r,engine.hand_features))
    trainer.suffix_seed_models=engine.model
    if prefix_mode=='p1':trainer.traversal_inference_rows=32768
    return engine


def refit(trainer,directory,steps,batch,progress,run):
    """The O4 fit on a frozen in-memory reservoir: no multi-GB input copy."""
    directory.mkdir(parents=True,exist_ok=True)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(17031+trainer.iteration)
        policy=trainer.average_policy()
        for pid,(model,buffer) in enumerate(zip((policy.model_p1,policy.model_p2),trainer.strategy_buffers)):
            sampler=None
            if getattr(trainer,'hybrid_p2',None) is not None:
                from liars_poker.training.frozen_strategy_samples import FrozenStrategySamples
                sampler=FrozenStrategySamples(buffer)
            fit_start=time.perf_counter()
            optimizer=torch.optim.Adam(model.parameters(),lr=1e-3)
            optimizer.load_state_dict(copy.deepcopy(trainer.strategy_optimizers[pid].state_dict()))
            for step in range(steps):
                lr=1e-5+.5*(1e-3-1e-5)*(1+math.cos(math.pi*step/max(1,steps-1)))
                for g in optimizer.param_groups:g['lr']=lr
                if sampler is not None:
                    x,y,mask,weight=sampler.sample(batch)
                else:
                    x,y,mask,weight=[v.to('cuda') for v in buffer.sample(batch)]
                weight=weight/weight.mean().clamp_min(1e-8)
                loss=(-(y*torch.log_softmax(model(x).masked_fill(~mask,-1e9),1)).sum(1)*weight).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                if not torch.isfinite(loss) or not torch.isfinite(norm):raise FloatingPointError('O4 fit nonfinite')
                optimizer.step()
                if (step+1)%250==0:
                    atomic_json(run/'status.json',dict(**progress,status='fitting_average',
                        player=pid+1,fit_step=step+1,fit_steps=steps,updated_utc=utc()))
            torch.cuda.synchronize()
            append_jsonl(run/'average_fit.jsonl',dict(iteration=trainer.iteration,player=pid+1,
                steps=steps,batch=batch,seconds=time.perf_counter()-fit_start,
                gpu_cache=bool(sampler and sampler.cached),
                cache_copy_seconds=sampler.copy_seconds if sampler else 0,
                cache_bytes=sampler.bytes if sampler else 0,utc=utc()))
            del sampler
        save_policy(policy.eval(),str(directory/'average_policy'))
    if getattr(trainer,'hybrid_p2',None) is not None:
        trainer.hybrid_p2.export(directory)
    atomic_json(directory/'READY.json',dict(iteration=trainer.iteration,steps=steps,batch=batch,utc=utc()))


def main():
    ap=argparse.ArgumentParser()
    for key in ('run','b','j','m'):ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--r',type=Path)
    ap.add_argument('--prefix-mode',choices=['both','p1'],default='both')
    ap.add_argument('--hybrid-p2',action='store_true')
    ap.add_argument('--hybrid-both',action='store_true')
    ap.add_argument('--snapshot-interval',type=int,default=125)
    ap.add_argument('--run-hours',type=float,default=0.)
    ap.add_argument('--batch-ceilings',type=int,nargs=2,default=[32768,131072])
    ap.add_argument('--eval-batch',type=int,default=2048)
    ap.add_argument('--batch',type=int,default=16384);ap.add_argument('--p2-batch',type=int,default=65536)
    ap.add_argument('--max-iterations',type=int,default=0)
    ap.add_argument('--smoke',action='store_true');ap.add_argument('--eval-games',type=int,default=16384)
    ap.add_argument('--fork-from',type=Path)
    ap.add_argument('--fork-updates',type=int,default=250)
    ap.add_argument('--root-ratio',type=float,default=0.)
    ap.add_argument('--edge-target',type=int,default=8_000_000)
    ap.add_argument('--regret-batch',type=int,default=4096)
    ap.add_argument('--regret-lr',type=float,default=3e-4)
    ap.add_argument('--screen-policy-only',action='store_true',help='Bounded fork: retain policies/logs, replay from source on interruption')
    a=ap.parse_args();torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    if a.hybrid_both:
        a.hybrid_p2=True
        global save_checkpoint
        from scripts.cfr69_hybrid_checkpoint import save_checkpoint
    if a.snapshot_interval<1:ap.error('Snapshot interval must be positive')
    if a.prefix_mode=='both' and a.r is None:ap.error('--r is required for a two-seat frozen prefix')
    if a.hybrid_p2 and (a.prefix_mode!='p1' or a.r is None):
        ap.error('--hybrid-p2 requires --prefix-mode p1 and --r for the tabular prior')
    run=a.run;run.mkdir(parents=True,exist_ok=True)
    atomic_json(run/'pid.json',dict(pid=os.getpid()))
    config=recipe(capacity=100000 if a.smoke and a.prefix_mode=='both' else 8_000_000,batch=a.batch)
    if a.fork_from:
        config.update(regret_batch_size=a.regret_batch,regret_fixed_lr=a.regret_lr,
                      edge_target=a.edge_target,root_ratio=a.root_ratio)
        if a.fork_updates<=0 or a.root_ratio<0:ap.error('Invalid fork budget/ratio')
        if not a.fork_from.is_file():ap.error('Source checkpoint does not exist')
        if (run/'latest_checkpoint.pt.zst').exists():
            ap.error('Fork destination already contains a checkpoint; use an independent run directory')
    elif a.screen_policy_only:ap.error('--screen-policy-only requires --fork-from')
    if a.prefix_mode=='p1':config.update(prefix_mode='p1',traversal_inference_rows=32768)
    if a.hybrid_p2:config.update(hybrid_p2=True,average_root_normalisation=True,tabular_prior_strength=1.)
    if a.hybrid_both:config.update(hybrid_both=True,snapshot_interval=a.snapshot_interval)
    if a.smoke and a.prefix_mode=='both':
        config.update(regret_train_steps=2,strategy_train_steps=2,regret_batch_size=128)
    controller=AdaptiveRegretLRController()
    checkpoint=run/'latest_checkpoint.pt.zst'
    if a.fork_from:checkpoint=a.fork_from
    hybrid_state=None
    if checkpoint.exists():
        scratch=Path('/dev/shm')/f'neural_suffix_resume_{os.getpid()}.pt'
        try:
            subprocess.run(['zstd','-dq','-f',str(checkpoint),'-o',str(scratch)],check=True)
            state=torch.load(scratch,map_location='cpu',weights_only=False)
            trainer=DeepCFRPlusTrainer.load_checkpoint(scratch,device='cuda')
            progress=state['experiment_progress']
            replay=ActionValueReplay.from_state_dict(state['action_value_replay'])
            fitter=ActionValueFitter(81,70);fitter.load_state_dict(state['action_value_fitter'])
            saved_rng=(state['torch_random_state'],state['torch_cuda_random_state'])
            if a.hybrid_p2:hybrid_state=state['hybrid_p2']
            del state
        finally:scratch.unlink(missing_ok=True)
    else:
        trainer=make_trainer(config);progress=dict(iteration=0,measured_training_s=0.,
            cumulative_sampled_claim_edges=0,cumulative_roots=[0,0],edges_per_root=[100.,100.],
            records_per_root=[1.,1.],next_snapshot=25,last_q_edges=0,last_snapshot=0)
        replay=ActionValueReplay(81);fitter=ActionValueFitter(81,70);saved_rng=None
    seed=attach(trainer,a.b,a.m,a.r,a.prefix_mode)
    if a.fork_from:
        trainer.regret_batch_size=a.regret_batch
        progress['fork_start']=trainer.iteration
        progress['next_snapshot']=trainer.iteration+min(125,a.fork_updates)
        a.max_iterations=trainer.iteration+a.fork_updates
    prefix_manifest=trainer.frozen_prefix.manifest()
    if a.hybrid_p2:
        from liars_poker.training.hybrid_p2 import HybridP2
        pairs,weights=deal_distribution(trainer.spec,seed.hands)
        if a.hybrid_both:
            from liars_poker.training.hybrid_both import HybridBoth,NoFrozenDecisions
            trainer.hybrid_p2=HybridBoth(a.m,a.r,seed.hand_features,pairs,weights)
            trainer.frozen_prefix=NoFrozenDecisions(trainer.hybrid_p2.prefix)
        else:
            trainer.hybrid_p2=HybridP2(a.m,a.r,seed.hand_features,pairs,weights)
        if hybrid_state is not None:trainer.hybrid_p2.load_state_dict(hybrid_state)
        del hybrid_state
        prefix_manifest=trainer.hybrid_p2.prefix.manifest()
    manifest_path=run/'manifest.json'
    if manifest_path.exists():
        old=json.loads(manifest_path.read_text())
        if old['prefix']!=prefix_manifest or old['settings']!=config:raise ValueError('Resume configuration changed')
    else:
        atomic_json(manifest_path,dict(settings=config,prefix=prefix_manifest,arguments={k:str(v) for k,v in vars(a).items()},
            init=(f'Fork from complete checkpoint {a.fork_from}; preserved replay, tables, optimizers and RNG' if a.fork_from else
                  'M10/R06 counterfactual-reach-scaled tabular priors; both trainable; zero averages; B suffix seed; empty replay'
                  if a.hybrid_both else 'R06 reach-scaled tabular prior; zero tabular averages; B suffix seed; empty neural replay'
                  if a.hybrid_p2 else 'B behavior for first update; zero regrets; empty replay; B initial strategy nets'),utc=utc()))
    if not checkpoint.exists():
        for net,model in zip(trainer.strategy_nets,seed.model):net.load_state_dict(model.state_dict())
    trainer.action_value_record_reference_batch=a.batch
    trainer.action_value_record_limit_per_layer=config['q_record_limit_per_layer']
    for buffer in trainer.regret_buffers:buffer.require_no_overwrite=True
    install_q(trainer,fitter,run)
    bc=TraversalBatchController.from_state_dict(progress['batch_controller']) if 'batch_controller' in progress else TraversalBatchController((a.batch,a.batch if a.smoke else a.p2_batch),torch.cuda.get_device_properties(0).total_memory)
    recovery=run/'batch_recovery.json'
    if recovery.exists():bc.set_ceilings(json.loads(recovery.read_text())['ceilings'])
    else:bc.set_ceilings(a.batch_ceilings)
    override_path=run/'batch_override.json'
    if override_path.exists():
        override=json.loads(override_path.read_text())
        bc.set_ceilings(override['ceilings'])
        bc.batches=override['batches'];bc.samples=[[],[]]
        bc.previous_sizes=[None,None];bc.previous_rates=[None,None]
        progress['batch_controller']=bc.state_dict()
        atomic_json(recovery,dict(ceilings=override['ceilings'],reason=override['reason'],utc=utc()))
        override_path.rename(run/f'batch_override_applied_{int(time.time())}.json')
        append_jsonl(run/'events.jsonl',dict(event='batch_override',iteration=trainer.iteration,**override))
    if saved_rng:
        torch.set_rng_state(saved_rng[0]);torch.cuda.set_rng_state_all(saved_rng[1])
    stopped=[False]
    signal.signal(signal.SIGTERM,lambda *_:stopped.__setitem__(0,True))
    signal.signal(signal.SIGINT,lambda *_:stopped.__setitem__(0,True))
    last_save=time.time()
    run_started=time.time()
    last_saved_iteration=trainer.iteration if checkpoint.exists() else -1
    def persist():
        if not a.screen_policy_only:
            save_checkpoint(trainer,run,progress,replay,fitter,controller)
    def status(phase,**extra):
        public={k:v for k,v in progress.items() if k!='batch_controller'}
        public['batches']=list(bc.batches)
        atomic_json(run/'status.json',dict(**public,status=phase,updated_utc=utc(),**extra))
    def assessment(path,label):
        status('evaluating',evaluation=label)
        with torch.random.fork_rng(devices=[0]):
            r_path=path.parent if a.hybrid_p2 and label!='baseline' else a.r
            m_path=path.parent if a.hybrid_both and label!='baseline' else a.m
            result=evaluate(path,m_path,r_path,a.b,a.j,run/'evaluations'/label,
                            games=256 if a.smoke else a.eval_games,batch=a.eval_batch,
                            prefix_mode='both' if a.hybrid_p2 else a.prefix_mode,reference_r=a.r,reference_m=a.m)
        append_jsonl(run/'evaluations.jsonl',dict(label=label,iteration=0 if label=='baseline' else trainer.iteration,
                                                metrics=result,utc=utc()))
    try:
        baseline=run/'evaluations'/'baseline'
        baseline_complete=(baseline/'metrics.json').exists() and (baseline/'progress.json').exists()
        if baseline_complete:
            baseline_complete=json.loads((baseline/'progress.json').read_text()).get('status')=='complete'
        if not baseline_complete:assessment(a.b,'baseline')
        if not checkpoint.exists():
            status('checkpointing');save_checkpoint(trainer,run,progress,replay,fitter,controller)
            last_saved_iteration=trainer.iteration
        while not stopped[0] and not (run/'PAUSE').exists():
            if a.max_iterations and trainer.iteration>=a.max_iterations:break
            if a.run_hours and time.time()-run_started>=3600*a.run_hours:break
            i=trainer.iteration+1
            target=10000 if a.smoke else 1_000_000 if i<=10 else 2_000_000 if i<=25 else 4_000_000 if i<=50 else a.edge_target
            # Allocate per-seat budgets from measured cost, without a fixed
            # historical 1:4 root ratio after changing the frozen prefix.
            counts=tuple(max(1024,min(16_777_216,round(target/2/max(.01,progress['edges_per_root'][p])),
                int(.75*config['regret_buffer_capacity']/max(.01,progress['records_per_root'][p])))) for p in (0,1))
            if a.root_ratio:
                from scripts.cfr69_screen_allocation import ratio_roots
                counts=ratio_roots(target,a.root_ratio,progress['edges_per_root'],
                                   progress['records_per_root'],config['regret_buffer_capacity'])
            # B's first-update suffix is short; fresh regret matching can make
            # the tree much larger. Do not jump roots by two orders of magnitude
            # on the first cost estimate.
            previous=progress.get('last_roots',[5000,5000])
            counts=tuple(min(count,max(1024,2*previous[p])) for p,count in enumerate(counts))
            for opt in trainer.regret_optimizers:
                for g in opt.param_groups:g['lr']=a.regret_lr
            status('training',next_iteration=i,roots=list(counts),edge_target=target)
            start=time.perf_counter();trainer._action_value_records=[]
            result=trainer.run_iteration(traversals_per_player=counts,traversal_batch_sizes=bc.effective_batches(counts),
                q_record_baseline=(128,a.batch))
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            if not all(math.isfinite(x) for x in result['regret_loss']+result['strategy_loss']):raise FloatingPointError('Training loss nonfinite')
            replay.add(trainer._action_value_records,validation=i%10==0);trainer._action_value_records=None
            events=bc.observe(counts,result['traversal_batch_metrics'],result['traversal_s_by_player'],result['sampled_claim_edges_by_player'])
            progress.update(iteration=i,batch_controller=bc.state_dict())
            progress['last_roots']=list(counts)
            progress['measured_training_s']+=seconds
            progress['cumulative_sampled_claim_edges']+=result['action_sampling']['sampled_claim_edges']
            progress['cumulative_roots']=[x+y for x,y in zip(progress['cumulative_roots'],counts)]
            for p in (0,1):
                progress['edges_per_root'][p]=max(.01,result['sampled_claim_edges_by_player'][p]/counts[p])
                progress['records_per_root'][p]=max(progress['records_per_root'][p]*.8,result['new_regret_records'][p]/counts[p])
            logged={k:v for k,v in result.items() if k!='traversal_batch_metrics'}
            if a.hybrid_p2:logged['tabular_both' if a.hybrid_both else 'tabular_p2']=trainer.hybrid_p2.metrics
            logged['peak_bytes_by_player']=[max((s['peak_bytes'] for s in rows),default=0) for rows in result['traversal_batch_metrics']]
            append_jsonl(run/'training.jsonl',{**logged,'utc':utc(),'iteration':i,'seconds':seconds,'roots':list(counts),
                'edge_target':target,'batches':bc.batches,'batch_events':events})
            print(f'iteration {i} {seconds:.2f}s edges={result["action_sampling"]["sampled_claim_edges"]:,} roots={counts} batches={bc.batches}',flush=True)
            if progress['cumulative_sampled_claim_edges']-progress['last_q_edges']>=100_000_000 or (i==10):
                status('fitting_q');q=fitter.fit(replay,steps=200);install_q(trainer,fitter,run)
                progress['last_q_edges']=progress['cumulative_sampled_claim_edges']
                append_jsonl(run/'q_fit.jsonl',dict(iteration=i,**q))
            if i>=progress['next_snapshot'] or (a.smoke and i==2) or (a.fork_from and i==a.max_iterations):
                label=f'{i:08d}i';directory=run/'snapshots'/label
                status('fitting_average')
                refit(trainer,directory,4 if a.smoke else 5000,128 if a.smoke else 16384,progress,run)
                atomic_json(directory/'composite.json',dict(prefix=prefix_manifest,
                    prefix_mode='both' if a.hybrid_p2 else a.prefix_mode,
                    tabular_p2=str(directory) if a.hybrid_p2 else None,
                    tabular_p1=str(directory) if a.hybrid_both else None,
                    fixed_public_depths=[] if a.hybrid_both else [0,2] if a.prefix_mode=='p1' else [0,1,2,3],
                    suffix=str(directory/'average_policy')))
                assessment(directory/'average_policy',label)
                progress['last_snapshot']=i;progress['next_snapshot']=i+(25 if i<100 else a.snapshot_interval)
                if a.hybrid_both:
                    progress['next_snapshot']=next((n for n in (125,250,500) if n>i),
                        (i//a.snapshot_interval+1)*a.snapshot_interval)
                status('checkpointing');persist();last_save=time.time()
                last_saved_iteration=i
            elif time.time()-last_save>900 or i==1:
                status('checkpointing');persist();last_save=time.time()
                last_saved_iteration=i
            status('running')
        if trainer.iteration!=last_saved_iteration:
            status('checkpointing');persist()
        status('paused' if stopped[0] or (run/'PAUSE').exists() else 'complete')
    except torch.cuda.OutOfMemoryError as exc:
        atomic_json(recovery,dict(ceilings=[max(128,n//2) for n in bc.batches],utc=utc()))
        status('recovering_oom',error='Reducing GPU batches and restoring the last complete checkpoint')
        # Do not serialize a partially updated CFR iteration.
        sys.exit(75)
    except BaseException as exc:
        status('failed',error=repr(exc));raise


if __name__=='__main__':main()
