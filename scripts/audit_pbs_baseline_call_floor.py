"""Read-only held-out CALL-floor diagnostics for the finite baseline fits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse,fcntl,gc,json,subprocess,sys,time,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.run_pbs_half_baseline_fit import load_data
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_deterministic_features import ActionFeatureValue
from scripts.pbs_shallow_offset import ShallowOffsetValue
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);after=Path(a.after)
    atomic_json(out/'status.json',dict(kind='waiting'))
    while True:
        if (after/'failed.json').exists():raise RuntimeError('Prior study failed.')
        if (after/'status.json').exists() and json.loads((after/'status.json').read_text()).get('kind')=='complete':break
        time.sleep(10)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    state,data,_,_,test,_=load_data();ids=torch.where(test)[0];data={k:v[ids] for k,v in data.items()}
    d,t,c=game55('cuda');builder=ActionFeatureValue(d,t,c).eval();n=len(ids)
    z={k:data[k].cuda() for k in ('last','actor','x','y','v0','v1')}
    with torch.no_grad():
        features=[]
        for ix in torch.arange(n,device=d.device).split(1024):features.append(builder.features(z['last'][ix],z['x'][ix],z['y'][ix],z['actor'][ix])[0])
        f=torch.cat(features);marginals=builder.marginals(z['x'],z['y']);hw=hand_weights(d,z['x'],z['y'],.1)
        call=builder.call_values(z['last'],z['x'],z['y'],z['actor']);acting=z['actor'].bool()[:,None]
        floor=torch.where(acting,call[1],call[0]);weights=torch.where(acting,hw[1],hw[0])
        groups={'fresh':data['is_fresh'],'historical':~data['is_fresh']}
        for zone in range(4):groups[f'fresh_zone{zone}']=data['is_fresh']&(data['zone']==zone)
        def score(values):
            v=torch.where(acting,values[1],values[0]);shortfall=(floor-v).clamp_min(0)
            errors=torch.stack([((values[s]-z[f'v{s}']).square()*hw[s]).sum(1) for s in (0,1)],1).mean(1)
            result={}
            for name,mask in groups.items():
                if bool(mask.any()):
                    result[name]=dict(rows=int(mask.sum()),rmse=float(errors[mask].mean().sqrt()),
                        weighted_violation_percent=100*float(((shortfall[mask]>.001)*weights[mask]).sum(1).mean()),
                        weighted_mean_shortfall=float((shortfall[mask]*weights[mask]).sum(1).mean()),
                        max_supported_shortfall=float(shortfall[mask].masked_fill(weights[mask]<1e-5,0).max()))
            return result
        results={'note':'Only the acting player has an immediate CALL option. Seed141920 selected checkpoints; signed-utility floor, >0.001 violation threshold, production 90/10 hand weights. Equilibrium-oriented diagnostic: finite/non-equilibrium policy values can legitimately fall below CALL. No values are changed.',
                 'models':{'teacher_targets':score((z['v0'],z['v1'])),'raw_half':score((f[:,builder.half_inputs-2*builder.h:builder.half_inputs-builder.h],f[:,builder.half_inputs-builder.h:builder.half_inputs]))}}
        configs=[('half','artifacts/pbs_half_baseline_fit_20261114/half_141920_selected.pt',HalfCallValue,None),
                 ('features','artifacts/pbs_action_features_20261114/features_141920_selected.pt',ActionFeatureValue,None),
                 ('shallow128','artifacts/pbs_shallow_offset_fit_20261114/fit/shallow_141920_selected.pt',ShallowOffsetValue,'artifacts/pbs_shallow_offset_fit_20261114/cache.pt'),
                 ('shallow16','artifacts/pbs_shallow_budget_20261114/updates16/fit/shallow_141920_selected.pt',ShallowOffsetValue,'artifacts/pbs_shallow_budget_20261114/updates16/cache.pt'),
                 ('control40k','artifacts/pbs_shallow_curriculum_20261114/fit/control_141920_selected.pt',ActionFeatureValue,None),
                 ('curriculum','artifacts/pbs_shallow_curriculum_20261114/fit/curriculum_141920_selected.pt',ActionFeatureValue,None)]
        old=make_model(d,t,c,state['model_config'],state['model']).eval();values=[[],[]]
        for ix in torch.arange(n,device=d.device).split(1024):
            v=old(z['last'][ix],z['x'][ix],z['y'][ix],z['actor'][ix])
            for s in (0,1):values[s].append(v[s])
        results['models']['B12']=score(tuple(torch.cat(v) for v in values));del old,state;gc.collect()
        for name,path,Model,cache in configs:
            checkpoint=torch.load(path,map_location='cpu',weights_only=False);net=Model(d,t,c).eval()
            for key,param in net.named_parameters():param.copy_(checkpoint['model'][key])
            ff=f[:,:net.input_size] if cache is None else None
            if cache:
                saved=torch.load(cache,map_location='cpu',weights_only=False)
                ff=torch.cat((f,torch.cat([v[ids] for v in saved['values']],1).cuda()),1);del saved
            values=[[],[]]
            for ix in torch.arange(n,device=d.device).split(1024):
                v=net.from_cached(ff[ix],*(m[ix] for m in marginals))
                for s in (0,1):values[s].append(v[s])
            results['models'][name]=score(tuple(torch.cat(v) for v in values));del net,ff,values;gc.collect()
        atomic_json(out/'results.json',results);atomic_json(out/'status.json',dict(kind='complete'))
        print(json.dumps({k:v['fresh'] for k,v in results['models'].items()},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--after',required=True);p.add_argument('--detach',action='store_true');a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if a.detach:
        with (out/'runner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',a.out,'--after',a.after],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)));raise SystemExit(0)
    try:main(a)
    except Exception:
        atomic_json(out/'failed.json',dict(error=traceback.format_exc()));raise
