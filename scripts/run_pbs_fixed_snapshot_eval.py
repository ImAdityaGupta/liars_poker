"""Evaluate an imported representation policy after B's control calibration.

Coefficients are transferred from B's pilot, never fitted on these matches.
Actual-match streams match B's independent confirmation for paired differences.
"""
import os,sys,json,time,math,fcntl,gc,argparse,traceback
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_pbs_rollout_control_eval import sha,combined,score
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_representation import make_model
from scripts.pbs_representation_runtime import RepresentationSearch
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.run_pbs30 import atomic_json


def paired_difference(a,b,columns,coefficients):
    """Paired trajectory differences; independent seats, no hand-pair pseudo-N."""
    seats=[]
    for s in (0,1):
        ya=np.asarray(a['scores'][s]);yb=np.asarray(b['scores'][s])
        assert ya.shape==yb.shape and len(ya)>1
        delta=ya-yb
        if columns:
            za=np.asarray(a['controls'][s])[:,columns];zb=np.asarray(b['controls'][s])[:,columns]
            delta+=(za-zb)@np.asarray(coefficients[s])
        mean=float(delta.mean())*100;se=float(delta.std(ddof=1))/math.sqrt(len(delta))*100
        seats.append(dict(difference_pp=mean,standard_error_pp=se,ci95_pp=[mean-1.96*se,mean+1.96*se],pairs=len(delta)))
    mean=sum(x['difference_pp'] for x in seats)/2
    se=math.sqrt(sum(x['standard_error_pp']**2 for x in seats))/2
    return dict(seats=seats,balanced_difference_pp=mean,balanced_ci95_pp=[mean-1.96*se,mean+1.96*se],
        interpretation='Imported A policy minus frozen B30, both against hybrid74k; positive favours A')


def load_target(plan,device):
    assert sha(plan['target'])==plan['sha256'],'Target changed after freezing'
    for path,digest in plan['implementation_sha256'].items():
        assert sha(path)==digest,('Target implementation differs from GPU A',path)
    state=torch.load(plan['target'],map_location='cpu',weights_only=False)
    assert state['round']==plan['round']
    assert state['model_config']==plan['config']['model_config']
    assert all(torch.isfinite(v).all() for v in state['model'].values())
    d,t,c=game55(device);net=make_model(d,t,c,state['model_config'],state['model']).eval()
    assert net.input_size==plan['config']['inputs']
    return d,t,c,net


def write_report(out,summary):
    lines=[f"# {summary['manifest']['label']} versus hybrid74k",'',
        'Coefficients transferred from the independent B30 pilot; no fitting on these games.',
        f"Completed {summary['confirmation_games_per_seat']} trajectories per seat.",'',
        '| Estimator | P1 win [95% CI] | P2 win [95% CI] | Balanced win [95% CI] | Paired A minus B [95% CI], pp |',
        '|---|---:|---:|---:|---:|']
    for name,r in summary['confirmation'].items():
        values=[f"{s['win_percent']:.3f}% [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]" for s in r['seats']]
        values.append(f"{r['balanced_win_percent']:.3f}% [{r['balanced_ci95'][0]:.3f}, {r['balanced_ci95'][1]:.3f}]")
        p=summary['paired_vs_B30'][name]
        values.append(f"{p['balanced_difference_pp']:+.3f} [{p['balanced_ci95_pp'][0]:+.3f}, {p['balanced_ci95_pp'][1]:+.3f}]")
        lines.append('|'+name+'|'+'|'.join(values)+'|')
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main(a):
    plan=json.loads(Path(a.plan).read_text());out=Path(plan['out']);out.mkdir(parents=True,exist_ok=True)
    total=int(plan.get('confirmation_games_per_seat',512))
    if total<128 or total%128:raise ValueError('Confirmation size must be a positive multiple of 128 per seat')
    pools=total//128
    torch.set_num_threads(1);torch.manual_seed(8111099);torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    if a.check_only:
        _,_,_,net=load_target(plan,'cpu')
        print(json.dumps(dict(validated=True,label=plan['label'],inputs=net.input_size,sha256=plan['sha256'])));return
    def log(**kw):
        event=dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
        atomic_json(out/'status.json',event)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
        print(json.dumps(event),flush=True)
    after=Path(plan['after']);lock=Path(plan['lock']).open('a');announced=False
    while True:
        assert Path(plan['training_pause']).exists(),'B training pause must remain authoritative'
        if not announced:log(kind='queued_after_B_confirmation',label=plan['label']);announced=True
        if (after/'status.json').exists():
            status=json.loads((after/'status.json').read_text())
            if status.get('kind')=='failed':raise RuntimeError('B comparison failed; inspect it before evaluating A')
        result=json.loads((after/'results.json').read_text()) if (after/'results.json').exists() else {}
        if result.get('complete'):
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:pass
        time.sleep(10)
    methods=result['methods'];counts=result['baseline_extension']['rollout_counts']
    manifest={**plan,'rollout_counts':counts,'methods':methods,'coefficient_source':str(after/'coefficients.json'),
        'coefficient_sha256':sha(after/'coefficients.json'),'seed_confirmation':result['manifest']['seed_confirmation'],
        'confirmation_games_per_seat':total,'primary_estimator':'combined_1024',
        'metric':'fixed-opponent wins; NOT exploitability','driver_sha256':sha(__file__)}
    if (out/'manifest.json').exists():
        previous=json.loads((out/'manifest.json').read_text())
        for key in ('sha256','methods','seed_confirmation','config','confirmation_games_per_seat'):assert previous[key]==manifest[key],key
    atomic_json(out/'manifest.json',manifest)
    d,t,c,net=load_target(plan,'cuda');op=Opponent55(path=plan['opponent'])
    def search():return RepresentationSearch(d,t,net,refresh=plan['config']['refresh'],batches=plan['config']['batches'],adaptive=True)
    log(kind='frozen_policy_ready',label=plan['label'],round=plan['round'])
    if not (out/'gpu_gate.json').exists():
        engine=search();seed=811105919
        base=evaluate_claim_order(engine,op,4,lambda **kw:None,updates=64,seed=seed);engine.clear()
        sampler=HybridRolloutControls(op,t,counts=counts,seed=seed+1,action_chunk=128,inference_rows=131072)
        check=evaluate_claim_order(engine,op,4,lambda **kw:None,updates=64,seed=seed,extra_controls=sampler);engine.clear()
        sd=float(np.max(np.abs(np.array(base['scores'])-check['scores'])))
        cd=float(np.max(np.abs(np.array(base['controls'])-np.array(check['controls'])[:,:,:2])))
        assert sd<1e-7 and cd<1e-6,(sd,cd)
        atomic_json(out/'gpu_gate.json',dict(passed=True,max_score_difference=sd,max_existing_control_difference=cd))
        del engine,sampler;gc.collect();torch.cuda.empty_cache()
        log(kind='gpu_gate_passed',max_score_difference=sd,max_existing_control_difference=cd)
    rows=[];reference=[];summary=dict(manifest=manifest,methods=methods)
    for i in range(pools):
        path=out/f'confirmation_{i:03d}.json';seed=manifest['seed_confirmation']+10000019*i
        if path.exists():record=json.loads(path.read_text())
        else:
            engine=search();sampler=HybridRolloutControls(op,t,counts=counts,seed=seed+500000003,
                action_chunk=128,inference_rows=131072)
            log(kind='pool_start',stage='confirmation',pool=i+1,pools=pools)
            def progress(**kw):log(stage='confirmation',pool=i+1,pools=pools,**kw)
            record=evaluate_claim_order(engine,op,128,progress,updates=4096,seed=seed,cohort_size=128,extra_controls=sampler)
            record.update(model_round=plan['round'],model_sha256=plan['sha256']);atomic_json(path,record)
            engine.clear();del engine,sampler;gc.collect();torch.cuda.empty_cache()
        assert record['seed']==seed and record['model_sha256']==plan['sha256']
        b=json.loads((after/f'confirmation_{i:03d}.json').read_text())
        assert b['seed']==seed and b['control_names']==record['control_names']
        rows.append(record);reference.append(b);data=combined(rows);ref=combined(reference)
        estimates={name:score(data,m['columns'],m['coefficients']) for name,m in methods.items()}
        base_var=estimates['existing_frozen']['balanced_observation_variance']
        for r in estimates.values():r['variance_ratio_vs_existing']=base_var/r['balanced_observation_variance']
        pairs={name:paired_difference(data,ref,m['columns'],m['coefficients']) for name,m in methods.items()}
        summary.update(confirmation=estimates,paired_vs_B30=pairs,confirmation_games_per_seat=data['trajectories_per_seat'],
            confirmation_seconds=data['seconds'],rollout_seconds=data['extra_seconds'],complete=i==pools-1)
        atomic_json(out/'results.json',summary);write_report(out,summary)
        log(kind='complete' if i==pools-1 else 'confirmation_pool_complete',completed_per_seat=data['trajectories_per_seat'],
            total_per_seat=total,primary=estimates['combined_1024'],paired=pairs['combined_1024'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    try:main(a)
    except Exception:
        plan=json.loads(Path(a.plan).read_text());out=Path(plan['out']);out.mkdir(parents=True,exist_ok=True)
        atomic_json(out/'status.json',dict(kind='failed',error=traceback.format_exc(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        raise
