"""Paired public-history bootstrap for the finite matched fitting screen."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.run_pbs30 import atomic_json


def bootstrap(a,b,lo,hi,seed=141922):
    history=np.stack((lo,hi),1)
    _,inverse=np.unique(history,axis=0,return_inverse=True)
    n=int(inverse.max())+1;counts=np.bincount(inverse,minlength=n)
    sums=np.stack([np.bincount(inverse,weights=v,minlength=n) for v in (a,b)],1)
    rng=np.random.default_rng(seed);deltas=[]
    for _ in range(20):
        ix=rng.integers(n,size=(100,n))
        mean=sums[ix].sum(1)/counts[ix].sum(1)[:,None]
        deltas.extend(np.sqrt(mean[:,1])-np.sqrt(mean[:,0]))
    return dict(rows=len(a),public_histories=n,call_rmse=float(np.sqrt(a.mean())),half_rmse=float(np.sqrt(b.mean())),
                delta_half_minus_call=float(np.sqrt(b.mean())-np.sqrt(a.mean())),ci95=np.quantile(deltas,[.025,.975]).tolist())


def main(a):
    out=Path(a.out);r=json.loads((out/'results.json').read_text())
    assert len(r['arms'])==4,'Wait for all four matched fits.'
    metadata=torch.load(out/'test_metadata.pt',map_location='cpu',weights_only=False)
    meta={k:v.numpy() for k,v in metadata.items()}
    groups={'fresh_ply4':meta['is_fresh']}
    for p in (4,6,8,10):groups[f'historical_ply{p}']=(~meta['is_fresh'])&(meta['ply']==p)
    result={'groups':{},'note':'Paired bootstrap of public histories, averaging squared errors over the two fixed seeds. Conditional on these seeds and frozen approximate targets; no policy-strength CI.'}
    errors={arm:torch.load(out/f'{arm}_errors.pt',map_location='cpu',weights_only=False) for arm in r['arms']}
    arm_names=(('control','curriculum') if any(k.startswith('curriculum_') for k in errors) else
               ('control','features') if any(k.startswith('control_') for k in errors) else
               ('half','shallow') if any(k.startswith('shallow_') for k in errors) else ('call','half'))
    result['arm_mapping']=dict(control=arm_names[0],candidate=arm_names[1])
    for version in ('selected','final'):
        e={label:np.mean([errors[f'{arm}_{s}'][version].numpy() for s in (141920,141921)],axis=0) for label,arm in zip(('call','half'),arm_names)}
        result['groups'][version]={}
        for label,mask in groups.items():
            if not mask.any():continue
            result['groups'][version][label]={name:bootstrap(e['call'][mask,s] if s is not None else e['call'][mask].mean(1),
                    e['half'][mask,s] if s is not None else e['half'][mask].mean(1),
                    meta['history_lo'][mask],meta['history_hi'][mask]) for name,s in [('both',None),('P1',0),('P2',1)]}
    result['selected_updates']={k:v['selected_step'] for k,v in r['arms'].items()}
    result['fit_seconds']={k:v['seconds'] for k,v in r['arms'].items()}
    result['total_seconds']=r['seconds']
    atomic_json(out/'paired_results.json',result)
    print(json.dumps(dict(fresh=result['groups']['selected']['fresh_ply4'],updates=result['selected_updates'],seconds=r['seconds']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
