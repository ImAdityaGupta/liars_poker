"""Finite cold, matched-offset comparison on frozen B12 replay/frontier data."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,copy,fcntl,gc,hashlib,json,math,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs55_query_learning import Replay,FIELDS
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_protected_supervision import histories
from scripts.pbs_ply4_study_analysis import public_fold,fresh_weights,arm_weights
from scripts.run_pbs30 import atomic_json,save


def load_data():
    state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    rp=Replay(capacity=state['replay']['capacity'],recent=state['replay']['recent']);rp.load_state_dict(state['replay'])
    old=rp.data
    fresh=torch.load('artifacts/pbs_ply4_study_20261114/strong_early/targets.pt',map_location='cpu',weights_only=False)['queries']
    nold,nnew=len(old['last']),len(fresh['last'])
    data={k:torch.cat((old[k],fresh[k])) for k in FIELDS+('history_lo','history_hi')}
    data['is_fresh']=torch.arange(nold+nnew)>=nold
    data['ply']=torch.tensor([h.bit_count() for h in histories(data)])
    data['zone']=torch.cat((torch.full((nold,),-1),fresh['zone']))
    data['query_kind']=torch.cat((torch.full((nold,),-1),fresh['query_kind']))
    fold=public_fold(data['history_lo'],data['history_hi'])
    cal=(fold==0)&(data['ply']>0);test=(fold==1)&(data['ply']>0)
    train=(fold>1)&(data['ply']>0)
    base=torch.cat((rp.weights(state['active']['round']),torch.zeros(nnew)))
    fresh_w=fresh_weights(data,train&data['is_fresh'])+fresh_weights(data,cal&data['is_fresh'])
    w=arm_weights(base,data['ply'],data['is_fresh'],fresh_w,train,cal,'fresh_ply4',fresh_fraction=.2)
    assert w[test].sum()==0
    keep=(data['ply']>0).nonzero().flatten()
    return state,{k:v[keep] for k,v in data.items()},train[keep],cal[keep],test[keep],w[keep]


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert Path('artifacts/pbs_strong_B_20261112/PAUSE').exists()
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    began=time.perf_counter()
    def log(**kw):
        row=dict(**kw,elapsed=time.perf_counter()-began,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    state,data,train,cal,test,sampling=load_data()
    log(kind='data_loaded',rows=len(train),train=int(train.sum()),calibration=int(cal.sum()),test=int(test.sum()))
    d,t,c=game55('cuda');h=len(c)
    config=dict(kind=state['model_config']['kind'],width=state['model_config'].get('width',512))
    Model=HalfCallValue
    arms=('call','half')
    if a.action_screen:
        from scripts.pbs_deterministic_features import ActionFeatureValue
        Model=ActionFeatureValue;arms=('control','features')
    shallow=None
    if a.shallow_screen:
        from scripts.pbs_shallow_offset import ShallowOffsetValue
        from scripts.pbs_deterministic_features import ActionFeatureValue
        Model=ShallowOffsetValue;arms=('half','shallow')
    if a.curriculum_screen:
        from scripts.pbs_shallow_offset import CurriculumValue
        Model=CurriculumValue;arms=('control','curriculum')
    if a.shallow_screen or a.curriculum_screen:
        cached=torch.load(a.shallow_screen or a.curriculum_screen,map_location='cpu',weights_only=False)
        assert bool(cached['done'].all())
        assert torch.equal(cached['history_lo'],data['history_lo']) and torch.equal(cached['history_hi'],data['history_hi'])
        assert torch.equal(cached['last'],data['last']) and cached['updates']>=1
        shallow_updates=int(cached['updates'])
        baseline_kind=cached.get('baseline_kind','adaptive_shallow_solve')
        assert torch.equal(cached['x'],data['x']) and torch.equal(cached['y'],data['y'])
        shallow=torch.cat(cached['values'],1).cuda();del cached
    torch.manual_seed(141920)
    builder=(ActionFeatureValue(d,t,c,**config) if a.shallow_screen else Model(d,t,c,**config)).eval()
    z={k:data[k].cuda() for k in ('last','actor','x','y','v0','v1')}
    feature_parts=[];marginal_parts=[];hand_parts=[]
    with torch.no_grad():
        for start in range(0,len(train),2048):
            sl=slice(start,start+2048)
            f,x,y,_=builder.features(z['last'][sl],z['x'][sl],z['y'][sl],z['actor'][sl])
            feature_parts.append(f);marginal_parts.append(builder.marginals(x,y));hand_parts.append(hand_weights(d,x,y,.1))
        features=torch.cat(feature_parts);marginals=tuple(torch.cat([v[s] for v in marginal_parts]) for s in (0,1))
        hw=tuple(torch.cat([v[s] for v in hand_parts]) for s in (0,1))
        ids=torch.arange(min(31,len(train)),device='cuda')
        parity=max(float((builder(z['last'][ids],z['x'][ids],z['y'][ids],z['actor'][ids])[s]-builder.from_cached(features[ids],*(v[ids] for v in marginals))[s]).abs().max()) for s in (0,1))
        assert parity<2e-6,parity
    del feature_parts,marginal_parts,hand_parts
    if a.shallow_screen:features=torch.cat((features,shallow),1)
    tids=train.nonzero().flatten().cuda();cids=cal.nonzero().flatten().cuda();eids=test.nonzero().flatten().cuda()
    tw=sampling[train].cuda();tw/=tw.sum();cw=sampling[cal].cuda();cw/=cw.sum()
    targets=(z['v0'],z['v1'])
    def groups(ids):
        ids=ids.cpu();g={'all':torch.ones(len(ids),dtype=torch.bool)}
        for fresh in (False,True):
            m=data['is_fresh'][ids]==fresh;prefix='fresh' if fresh else 'historical'
            g[prefix]=m
            for ply in (4,6,8,10,12):g[f'{prefix}/ply{ply}']=m&(data['ply'][ids]==ply)
        for zone in range(4):g[f'fresh/zone{zone}']=data['is_fresh'][ids]&(data['zone'][ids]==zone)
        return {k:v.cuda() for k,v in g.items() if bool(v.any())}
    cgroups,egroups=groups(cids),groups(eids)
    @torch.no_grad()
    def errors(net,ids):
        rows=[]
        for ix in ids.split(2048):
            v=net.from_cached(features[ix],*(m[ix] for m in marginals))
            rows.append(torch.stack([((v[s]-targets[s][ix]).square()*hw[s][ix]).sum(1) for s in (0,1)],1))
        return torch.cat(rows)
    def describe(e,g):
        return {label:dict(rows=int(mask.sum()),rmse=float(e[mask].mean().sqrt()),seat_rmse=e[mask].mean(0).sqrt().tolist()) for label,mask in g.items()}
    @torch.no_grad()
    def calibration(net):
        e=errors(net,cids)
        return dict(objective=float((e.mean(1)*cw).sum().sqrt()),groups=describe(e,cgroups))
    result=dict(protocol=dict(alpha=.5,steps=a.steps,batch=1024,lr=1e-4,loss='huber_beta0.1',seeds=[141920,141921],
        training_fresh_share=.2,calibration_fresh_share=.5,hand_floor=.1,selection='minimum calibration objective; no early stopping',
        input_size=builder.input_size,shared_inputs='B12 augmented-density inputs including exact CALL, plus fixed-half baseline for both arms',
        split='whole public history hash: 0 calibration, 1 final test, 2-7 training',
        test_reuse='Previously inspected frozen diagnostic panel, not a new independent confirmation set.',
        targets='Frozen B12 historical replay + 953 fresh ply4 labels, 129 upgraded to4096 updates'),
        counts=dict(train=int(train.sum()),calibration=int(cal.sum()),test=int(test.sum()),fresh_train=int((train&data['is_fresh']).sum()),fresh_calibration=int((cal&data['is_fresh']).sum()),fresh_test=int((test&data['is_fresh']).sum())),
        parity_max_error=parity,arms={})
    save(out/'test_metadata.pt',{k:data[k][test] for k in ('history_lo','history_hi','is_fresh','ply','zone','query_kind')})
    if a.action_screen:
        result['protocol'].update(experiment='action feature screen',
            shared_inputs='Half offset in BOTH arms; identical 5370-input networks; extra action features zeroed only in control')
    if a.shallow_screen:
        result['protocol'].update(experiment='restricted-game offset screen',input_size=features.shape[1],shallow_updates=shallow_updates,baseline_kind=baseline_kind,
            shared_inputs='Identical action features, half values, and restricted-game values; only residual offset changes')
    if a.curriculum_screen:
        result['protocol'].update(experiment='restricted-game pretraining curriculum',
            shared_inputs='Same deployable 5370-input half-offset/action-feature models; no shallow solve input',
            targets='Control: deeper targets throughout. Curriculum: shallow targets for first half, deeper targets for second half; persistent Adam and identical LR/sample schedule.')
    # Frozen warm B12 is context, not an equal-training-budget control.
    with torch.no_grad():
        old=make_model(d,t,c,state['model_config'],state['model']).eval();old_errors=[]
        for ix in eids.split(1024):
            v=old(z['last'][ix],z['x'][ix],z['y'][ix],z['actor'][ix])
            old_errors.append(torch.stack([((v[s]-targets[s][ix]).square()*hw[s][ix]).sum(1) for s in (0,1)],1))
        result['warm_B12_reference']=describe(torch.cat(old_errors),egroups)
    del old,builder,state
    gc.collect();torch.cuda.empty_cache()
    log(kind='features_ready',feature_gib=features.numel()*features.element_size()/2**30,parity=parity)
    for seed in (141920,141921):
        initial=None
        # Generate one shared sample stream independent of model/arm execution.
        gen=torch.Generator(device='cuda').manual_seed(seed+100000)
        schedule=tids[torch.multinomial(tw,a.steps*1024,replacement=True,generator=gen)].reshape(a.steps,1024)
        digest=hashlib.sha256(schedule[:100].cpu().numpy().tobytes()).hexdigest()
        for offset in arms:
            torch.manual_seed(seed);net=Model(d,t,c,offset=offset,**config)
            if a.shallow_screen:net.shallow_updates=shallow_updates
            params={k:v.detach().cpu().clone() for k,v in net.named_parameters()}
            if initial is None:initial=params
            else:assert all(torch.equal(v,initial[k]) for k,v in params.items())
            del params
            optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
            start=time.perf_counter();history=[];best=calibration(net);best_step=0
            best_state={k:v.detach().cpu().clone() for k,v in net.named_parameters()}
            key=f'{offset}_{seed}';log(kind='arm_start',arm=key,calibration=best,sample_digest=digest)
            for step,ix in enumerate(schedule,1):
                rate=1e-4*(.75+.25*math.cos(math.pi*step/a.steps))
                for group in optimizer.param_groups:group['lr']=rate
                pred=net.from_cached(features[ix],*(m[ix] for m in marginals))
                supervised=(shallow[:,:h],shallow[:,h:]) if a.curriculum_screen and offset=='curriculum' and step<=a.steps//2 else targets
                loss=sum((F.smooth_l1_loss(pred[s],supervised[s][ix],beta=.1,reduction='none')*hw[s][ix]).sum(1).mean() for s in (0,1))/2
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True);optimizer.step()
                if step%500==0 or step==a.steps:
                    score=calibration(net)
                    if score['objective']<best['objective']:
                        best=score;best_step=step;best_state={k:v.detach().cpu().clone() for k,v in net.named_parameters()}
                    event=dict(step=step,calibration=score,loss=float(loss.detach()),seconds=time.perf_counter()-start)
                    history.append(event);log(kind='fit_progress',arm=key,best_step=best_step,**event)
            final_error=errors(net,eids);final=describe(final_error,egroups)
            save(out/f'{key}_final.pt',dict(model={k:v.detach().cpu() for k,v in net.named_parameters()},model_config=net.config(),step=a.steps))
            with torch.no_grad():
                for k,v in net.named_parameters():v.copy_(best_state[k])
            chosen_error=errors(net,eids);chosen=describe(chosen_error,egroups)
            save(out/f'{key}_selected.pt',dict(model=best_state,model_config=net.config(),step=best_step))
            save(out/f'{key}_errors.pt',dict(selected=chosen_error.cpu(),final=final_error.cpu()))
            result['arms'][key]=dict(selected_step=best_step,calibration=best,test=chosen,final_test=final,history=history,seconds=time.perf_counter()-start,sample_digest=digest)
            atomic_json(out/'results.json',result)
            log(kind='arm_complete',arm=key,selected_step=best_step,seconds=time.perf_counter()-start,fresh_test=chosen['fresh'],historical_test=chosen['historical'])
            del net,optimizer,best_state;gc.collect();torch.cuda.empty_cache()
        del schedule,initial
    result['seconds']=time.perf_counter()-began;atomic_json(out/'results.json',result)
    log(kind='complete',seconds=result['seconds'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=20000);p.add_argument('--detach',action='store_true');p.add_argument('--action-screen',action='store_true');p.add_argument('--shallow-screen');p.add_argument('--curriculum-screen');a=p.parse_args()
    assert sum(map(bool,(a.action_screen,a.shallow_screen,a.curriculum_screen)))<=1
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--steps',str(a.steps)]+(['--action-screen'] if a.action_screen else [])+(['--shallow-screen',a.shallow_screen] if a.shallow_screen else [])+(['--curriculum-screen',a.curriculum_screen] if a.curriculum_screen else []),stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'pid.json',dict(pid=proc.pid));print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
