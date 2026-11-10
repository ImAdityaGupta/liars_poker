"""Read-only CPU audit of saved PBS30 targets/models. Never starts GPU search."""
import sys,json,time,hashlib,math,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs30_runtime import game30,new_model
from scripts.pbs18_block_learning import split_mask


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);out=Path(a.out);start=time.time()
    summary=json.loads((out/'summary.json').read_text());history=summary['training']
    d,t,c=game30('cpu');net=new_model(d,t,c);latest=history[-1]['round']
    result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'latest_round':latest,
            'source_hashes':{p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (
                'scripts/pbs30_training.py','scripts/pbs30_runtime.py','scripts/pbs30_sampling.py',
                'scripts/pbs30_evaluation.py','scripts/pbs18_core.py','scripts/pbs18_value_v2.py')}}
    result['training']={
        'collection_seconds':sum(r['collection']['seconds'] for r in history),
        'fit_seconds':sum(r['fit']['seconds'] for r in history),
        'targets':sum(r['collection']['targets'] for r in history),
        'episodes':sum(r['collection']['episodes'] for r in history),
        'fallbacks':sum(r['collection']['fallbacks'] for r in history),
        'impossible_joint_recorded':sum(r['collection'].get('impossible_joint',0) for r in history),
        'rounds_without_impossible_counter':[r['round'] for r in history if 'impossible_joint' not in r['collection']],
        'fit_selected_steps':{str(n):sum(r['fit']['selected_step']==n for r in history) for n in (0,500,1000,1500,2000)},
        'by_last':{str(k):sum(r['collection']['by_last'].get(str(k),0) for r in history) for k in range(-1,30)}}
    result['parameter_count']=sum(p.numel() for p in net.parameters())
    result['snapshots']=[]
    for rnd in (1,13,24,42,latest):
        net.load_state_dict(torch.load(out/f'round{rnd:04d}.pt',map_location='cpu',weights_only=False)['model'])
        data=torch.load(out/f'targets{rnd:04d}.pt',map_location='cpu',weights_only=False)
        valid=split_mask(data);rng=np.random.default_rng(17+rnd)
        chosen=rng.choice(len(valid),min(4096,len(valid)),replace=False)
        # Include all opening rows to inspect this otherwise unvalidated input.
        chosen=np.unique(np.r_[chosen,np.flatnonzero(data['last'].numpy()<0)])
        z={k:v[chosen] for k,v in data.items()};pred=[]
        for i in range(0,len(chosen),256):
            pred.append(net(z['last'][i:i+256],z['x'][i:i+256],z['y'][i:i+256],z['actor'][i:i+256]))
        pred=torch.stack([torch.cat([p[s] for p in pred]) for s in (0,1)],1)
        target=torch.stack([z['v0'],z['v1']],1);error=(pred-target).square()
        own=torch.stack([z['x'],z['y']],1);mass=torch.stack([z['y']@d.T,z['x']@d],1)
        masks={'all':torch.ones_like(error,dtype=torch.bool),'impossible_hand':mass==0,
               'zero_own_but_possible':(own==0)&(mass>0),'positive_own':(own>0)&(mass>0)}
        measures={}
        for name,mask in masks.items():
            measures[name]=dict(count=int(mask.sum()),fraction=float(mask.float().mean()),
                                rmse=float(error[mask].mean().sqrt()) if mask.any() else None)
        for name,mask in [('early',z['last']<10),('middle',(z['last']>=10)&(z['last']<20)),('late',z['last']>=20),
                          ('train',~valid[chosen]),('holdout',valid[chosen]),('opening',z['last']<0)]:
            measures[name]=dict(rows=int(mask.sum()),rmse=float(error[mask].mean().sqrt()) if mask.any() else None)
        joint=own*mass;normal=joint.sum(2).clamp_min(1e-30)
        weighted=((error*joint).sum(2)/normal).mean().sqrt()
        canonical=torch.cat([data['last'][:,None],data['x'],data['y']],1).numpy()
        unique=len(np.unique(np.round(canonical,6),axis=0))
        result['snapshots'].append(dict(round=rnd,rows=len(valid),audited_rows=len(chosen),
            unique_rounded_rows=unique,actor_counts={str(k):int((data['actor']==k).sum()) for k in (0,1)},
            metrics=measures,joint_weighted_rmse=float(weighted),
            prediction_abs_max=float(pred.abs().max()),target_abs_max=float(target.abs().max()),
            prediction_outside_payoff_fraction=float((pred.abs()>1.001).float().mean()),
            target_outside_payoff_fraction=float((target.abs()>1.001).float().mean()),
            possible_prediction_abs_max=float(pred[mass>0].abs().max()),
            positive_own_outside_payoff_fraction=float((pred[(own>0)&(mass>0)].abs()>1.001).float().mean()),
            possible_target_abs_max=float(target[mass>0].abs().max()),
            zero_sum_target_max=float(((target*joint).sum(2)/normal).sum(1).abs().max()),
            opening_target=target[z['last']<0].tolist(),opening_prediction=pred[z['last']<0].tolist()))
        print(f'CPU audit round {rnd} complete',flush=True)
    # Final four-round held-out score and the exact sampling distribution used by fit().
    replay=[torch.load(out/f'targets{r:04d}.pt',map_location='cpu',weights_only=False) for r in range(latest-3,latest+1)]
    data={k:torch.cat([r[k] for r in replay]) for k in replay[0]};valid=split_mask(data)
    ids=(~valid).nonzero().flatten();fresh=ids>=len(data['last'])-len(replay[-1]['last'])
    weights=data['count'][ids].clone()
    for group in (fresh,~fresh):
        opening=group&(data['last'][ids]<0);other=group&~opening
        weights[opening]*=.05/weights[opening].sum();weights[other]*=.95/weights[other].sum()
    weights/=weights.sum()
    result['final_fit_distribution']={name:float(weights[mask].sum()) for name,mask in (
        ('opening',data['last'][ids]<0),('early_nonopening',(data['last'][ids]>=0)&(data['last'][ids]<10)),
        ('middle',(data['last'][ids]>=10)&(data['last'][ids]<20)),('late',data['last'][ids]>=20))}
    result['final_replay_rows']=len(valid);result['final_holdout_rows']=int(valid.sum())
    result['elapsed_cpu_audit_seconds']=time.time()-start
    dest=Path(a.dest);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='snapshots'},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs30_20261104/main')
    p.add_argument('--dest',default='artifacts/pbs30_20261104/recipe_audit.json');main(p.parse_args())
