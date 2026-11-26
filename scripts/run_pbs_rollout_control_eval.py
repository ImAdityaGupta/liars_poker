"""Freeze paused B; compare rollout controls with independent calibration/scoring.

No training resumes. Actual search deployment remains 4096/refresh4 with B's
saved batches and matching private-current/average-belief handoff.
"""
import os,sys,json,time,hashlib,shutil,argparse,traceback,math,fcntl,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs_match_controls import fit_coefficients,summarize_controlled
from scripts.run_pbs30 import atomic_json


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def combined(records):
    return dict(scores=[sum((r['scores'][s] for r in records),[]) for s in (0,1)],
        controls=[sum((r['controls'][s] for r in records),[]) for s in (0,1)],
        seconds=sum(r['seconds'] for r in records),extra_seconds=sum(r['extra_control_stats']['seconds'] for r in records),
        trajectories_per_seat=sum(r['games_per_seat'] for r in records))


def score(data,columns,coefficients):
    seats=[]
    for s in (0,1):
        z=np.array(data['controls'][s])[:,columns] if columns else np.zeros((len(data['scores'][s]),1))
        seats.append(summarize_controlled(data['scores'][s],z,coefficients[s]))
    mean=sum(s['win_percent'] for s in seats)/2
    radius=98*math.sqrt(sum(s['standard_error']**2 for s in seats))
    return dict(seats=seats,balanced_win_percent=mean,balanced_ci95=[mean-radius,mean+radius],
        balanced_half_width_pp=radius,balanced_observation_variance=sum(s['variance'] for s in seats)/4)


def fit_methods(data,old,counts=(4,16,64)):
    columns={'raw':[],'existing_frozen':[0,1],'existing_refit':[0,1]}
    for i,n in enumerate(counts,2):
        columns[f'rollout_{n}']=[i];columns[f'combined_{n}']=[0,1,i]
    methods={}
    for name,ix in columns.items():
        co=[[0.],[0.]] if not ix else old if name=='existing_frozen' else [
            fit_coefficients(data['scores'][s],np.array(data['controls'][s])[:,ix]) for s in (0,1)]
        methods[name]=dict(columns=ix,coefficients=co,pilot=score(data,ix,co),
            calibration_trajectories_per_seat=data['trajectories_per_seat'])
    return methods


def benchmark_panels(op,t,panels,log):
    prepared=[]
    for panel in panels.values():
        p={k:(v.to(t.device) if torch.is_tensor(v) else v) for k,v in panel.items()}
        # Fill larger rollout batches; four recorded positions alone would
        # misleadingly favour small chunks. Duplicates are timing-only.
        for k,v in list(p.items()):
            if torch.is_tensor(v):p[k]=v.repeat((8,)+(1,)*(v.ndim-1))
            elif k=='histories':p[k]=v*8
        prepared.append(p)
    rows=[]
    for action_chunk,inference in ((64,4096),(256,16384),(1024,65536),(256,65536),(1024,16384),(2048,131072)):
        sampler=HybridRolloutControls(op,t,counts=(64,),seed=991,action_chunk=action_chunk,inference_rows=inference)
        for p in prepared:sampler.baselines(**p)
        row=dict(**sampler.stats())
        # stats' inference_rows is the number processed, retain chunk separately.
        row['inference_rows']=inference;rows.append(row);log(kind='rollout_batch_probe',result=row)
    best=min(rows,key=lambda r:r['seconds'])
    costs={}
    for count in (4,16,64):
        sampler=HybridRolloutControls(op,t,counts=(count,),seed=992,action_chunk=best['action_chunk'],inference_rows=best['inference_rows'])
        for p in prepared:sampler.baselines(**p)
        costs[str(count)]=sampler.stats()
    return dict(rows=rows,best=best,costs=costs,scope='saved smoke positions; timing projection, not an independent production run')


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);source=Path(a.source)
    def log(**kw):
        e=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',e)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(e)+'\n')
        print(json.dumps(e),flush=True)
    lock=(source.parent/'pbs_dual_gpu.lock').open('a')
    log(kind='waiting_for_B_saved_pause')
    while True:
        assert (source/'PAUSE').exists(),'Do not compete with resumed training'
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(10)
    assert json.loads((source/'status.json').read_text())['kind']=='paused'
    if not (out/'manifest.json').exists():
        status=json.loads((source/'status.json').read_text());r=status['round'];original=source/f'round{r:04d}.pt'
        shutil.copy2(original,out/'target.pt');assert sha(original)==sha(out/'target.pt')
        cfg=json.loads((source/'config.json').read_text())
        old=json.loads(Path(cfg['coefficients']).read_text())['coefficients']
        atomic_json(out/'manifest.json',dict(source=str(original),round=r,sha256=sha(original),config=cfg,old_coefficients=old,
            pilot_games_per_seat=256,confirmation_games_per_seat=512,search_updates=4096,refresh=4,
            seed_pilot=811101701,seed_confirmation=811102703,rollout_counts=[4,16,64],
            code_sha256={p:sha(p) for p in ('scripts/pbs69_claim_order_eval.py','scripts/pbs_hybrid_rollout_controls.py',__file__)},
            metric='fixed-opponent wins, not exploitability',gpu='B 58333403 RTX5090',
            pause='Training stays paused; no attacker training in this experiment'))
    manifest=json.loads((out/'manifest.json').read_text());assert sha(out/'target.pt')==manifest['sha256']
    torch.set_num_threads(1);torch.manual_seed(8111099);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=SeatValue(d,t,c).cuda().eval()
    state=torch.load(out/'target.pt',map_location='cpu',weights_only=False);net.load_state_dict(state['model']);del state
    op=Opponent55(path=manifest['config']['opponent'])
    def search():return SeatSearch(d,t,net,method='average',refresh=4,batches=manifest['config']['batches'],adaptive=True)
    log(kind='frozen_policy_ready',round=manifest['round'],sha256=manifest['sha256'])
    if not (out/'gpu_gate.json').exists():
        engine=search();base=evaluate_claim_order(engine,op,4,lambda **kw:None,updates=64,seed=81110991);engine.clear()
        extra=HybridRolloutControls(op,t,seed=81110992,capture=True)
        check=evaluate_claim_order(engine,op,4,lambda **kw:None,updates=64,seed=81110991,extra_controls=extra);engine.clear()
        max_score=float(np.max(np.abs(np.array(base['scores'])-check['scores'])))
        max_control=float(np.max(np.abs(np.array(base['controls'])-np.array(check['controls'])[:,:,:2])))
        assert max_score<1e-7 and max_control<1e-6,(max_score,max_control)
        # Direct hand-row hybrid inference must agree with the established all-hand path.
        histories=[1,3,15,31];maximum=0.
        for actor in (0,1):
            hs=[v for v in histories if int(v).bit_count()%2==actor]
            full=op.tensor_probabilities(hs,actor)
            for i,hid in enumerate(hs):
                bits=op.features.new_tensor([[(hid>>j)&1 for j in range(69)]]).expand(len(c),-1)
                logits=op.models[actor](torch.cat((op.features,bits),1));logits[:,1:].masked_fill_(torch.arange(69,device=d.device)[None]<=hid.bit_length()-1,-torch.inf)
                maximum=max(maximum,float((torch.softmax(logits,1)-full[i]).abs().max()))
        assert maximum<2e-6,maximum
        torch.save(extra.panels,out/'smoke_panels.pt')
        atomic_json(out/'gpu_gate.json',dict(passed=True,max_score_difference=max_score,max_existing_control_difference=max_control,
            max_hybrid_hand_row_difference=maximum,smoke=check['extra_control_stats']))
        log(kind='gpu_gate_passed',raw_score_difference=max_score)
    if not (out/'tuning.json').exists():
        panels=torch.load(out/'smoke_panels.pt',weights_only=False,map_location='cpu')
        atomic_json(out/'tuning.json',benchmark_panels(op,t,panels,log))
    tuning=json.loads((out/'tuning.json').read_text());best=tuning['best']
    # Extend baseline precision using a SEPARATE calibration pool, selected
    # before any confirmation pool completed. Keep original pilot coefficients.
    counts=(4,16,64,256,1024)
    extension=json.loads((out/'baseline_extension.json').read_text())
    extension.update(rollout_counts=list(counts),seed_calibration=811103709,
        driver_sha256=sha(__file__),max_rollout_rows_per_chunk=131072)
    atomic_json(out/'baseline_extension.json',extension)
    if not (out/'high_count_tuning.json').exists():
        panels=torch.load(out/'smoke_panels.pt',weights_only=False,map_location='cpu')
        costs={}
        for count in counts:
            sampler=HybridRolloutControls(op,t,counts=(count,),seed=993,
                action_chunk=min(best['action_chunk'],131072//count),inference_rows=best['inference_rows'])
            for panel in panels.values():
                panel={k:(v.to(t.device) if torch.is_tensor(v) else v) for k,v in panel.items()}
                for k,v in list(panel.items()):
                    if torch.is_tensor(v):panel[k]=v.repeat((8,)+(1,)*(v.ndim-1))
                    elif k=='histories':panel[k]=v*8
                sampler.baselines(**panel)
            costs[str(count)]=sampler.stats()
            log(kind='high_count_probe',count=count,result=costs[str(count)])
        atomic_json(out/'high_count_tuning.json',dict(costs=costs,scope='replicated saved panels; projected standalone costs'))
    high_tuning=json.loads((out/'high_count_tuning.json').read_text())
    methods=None;summary=dict(manifest=manifest,tuning=tuning,baseline_extension=extension,high_count_tuning=high_tuning)
    stages=(('pilot',256,manifest['seed_pilot']),('pilot_high',128,extension['seed_calibration']),
        ('confirmation',512,manifest['seed_confirmation']))
    for stage,count,base_seed in stages:
        records=[]
        for i in range(count//128):
            path=out/f'{stage}_{i:03d}.json'
            if path.exists():record=json.loads(path.read_text())
            else:
                stage_counts=(4,16,64) if stage=='pilot' else counts
                engine=search();extra=HybridRolloutControls(op,t,counts=stage_counts,seed=base_seed+500000003+10000019*i,
                    action_chunk=min(best['action_chunk'],131072//max(stage_counts)),
                    inference_rows=best['inference_rows'],capture=True)
                log(kind='pool_start',stage=stage,pool=i+1,pools=count//128,round=manifest['round'])
                def progress(**kw):log(stage=stage,pool=i+1,pools=count//128,**kw)
                record=evaluate_claim_order(engine,op,128,progress,updates=4096,seed=base_seed+10000019*i,
                    extra_controls=extra,cohort_size=128)
                record.update(model_round=manifest['round'],model_sha256=manifest['sha256']);atomic_json(path,record)
                torch.save(extra.panels,out/f'{stage}_{i:03d}_panels.pt')
                engine.clear();del engine,extra;gc.collect();torch.cuda.empty_cache()
            assert record['model_sha256']==manifest['sha256'] and record['seed']==base_seed+10000019*i
            records.append(record);data=combined(records)
            if stage=='confirmation':
                results={name:score(data,m['columns'],m['coefficients']) for name,m in methods.items()}
                summary.update(confirmation=results,confirmation_games_per_seat=data['trajectories_per_seat'],confirmation_seconds=data['seconds'])
                atomic_json(out/'results.json',summary)
                log(kind='confirmation_pool_complete',completed_per_seat=data['trajectories_per_seat'],total_per_seat=count,results=results)
            else:log(kind='pilot_pool_complete',completed_per_seat=data['trajectories_per_seat'],total_per_seat=count)
        if stage=='pilot':
            methods=fit_methods(data,manifest['old_coefficients']);summary.update(methods=methods,pilot_seconds=data['seconds'])
            atomic_json(out/'coefficients.json',methods);atomic_json(out/'results.json',summary)
            log(kind='pilot_coefficients_frozen',methods=methods)
        elif stage=='pilot_high':
            new_methods=fit_methods(data,manifest['old_coefficients'],counts)
            methods.update({name:m for name,m in new_methods.items() if name.endswith(('_256','_1024'))})
            summary.update(methods=methods,extra_calibration_seconds=data['seconds'])
            atomic_json(out/'coefficients.json',methods);atomic_json(out/'results.json',summary)
            log(kind='extended_coefficients_frozen',methods=methods)
        else:
            no_extra=data['seconds']-data['extra_seconds']
            baseline_var=summary['confirmation']['existing_frozen']['balanced_observation_variance']
            for name,res in summary['confirmation'].items():
                n=next((str(k) for k in counts if name.endswith('_'+str(k))),None)
                extra_cost=0 if n is None else data['extra_seconds']*high_tuning['costs'][n]['seconds']/high_tuning['costs']['1024']['seconds']
                total=no_extra+extra_cost
                res.update(projected_standalone_seconds=total,variance_ratio_vs_existing=baseline_var/res['balanced_observation_variance'],
                    projected_information_per_second_ratio=no_extra*baseline_var/(total*res['balanced_observation_variance']),
                    actual_joint_comparison_seconds=data['seconds'])
            summary['complete']=True;atomic_json(out/'results.json',summary)
            log(kind='complete',round=manifest['round'],results=summary['confirmation'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='artifacts/pbs55_seat_B_20261110')
    p.add_argument('--out',default='artifacts/pbs55_rollout_controls_20261110');a=p.parse_args()
    try:main(a)
    except Exception:
        out=Path(a.out);out.mkdir(exist_ok=True,parents=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
