"""CPU-only variance pilot: use the frozen 2x2 game as a starting-PBS control.

Never changes policies or published scores. Only source N2 P1 indices0:64
are used to fit coefficients. Fresh indices64+ are reserved for validation.
"""
from collections import defaultdict
import argparse, json, time
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT, SOURCE, atomic
from scripts.pbs_grouped_continuation_fit import GroupedFit


@torch.no_grad()
def predict(rows,d,t,experts,updates):
    by=defaultdict(list)
    for i,r in enumerate(rows):by[(r['history'].bit_length()-1,r['history'].bit_count()%2)].append(i)
    out=np.empty(len(rows));base=experts.mean((1,2))
    for (last,actor),ids in sorted(by.items()):
        model=GroupedFit(d,t,base,[last],'game');model.experts.copy_(experts[last:last+1])
        for begin in range(0,len(ids),128):
            ii=ids[begin:begin+128]
            x,y=[torch.stack([rows[i][k] for i in ii]).to(d) for k in ('x','y')]
            if actor:x,y=y,x
            values=model.predict(x[None],y[None],updates=updates)[0,:,:len(d)]
            w=x*(y@d.T);w/=w.sum(1,keepdim=True)
            utility=(values*w).sum(1)
            out[ii]=((1+utility*(1 if actor==0 else -1))/2).numpy()
    return out


def coefficients(y,x):
    xx=x-x.mean(0);yy=y-y.mean()
    ridge=.01*np.trace(xx.T@xx)/x.shape[1]
    return np.linalg.solve(xx.T@xx+max(ridge,1e-9)*np.eye(x.shape[1]),-(xx.T@yy)).clip(-2,2)


def main(full=False):
    torch.set_num_threads(2);start=time.perf_counter()
    folder=OUT/'exact/p6/N2/p0';score=json.loads((folder/'score.json').read_text())
    rr=[json.loads((folder/f'records/{i:06d}.json').read_text()) for i in range(64)]
    frontier=torch.load(folder/'frontier.pt',map_location='cpu',weights_only=False)
    meta=json.loads((SOURCE/'manifest.json').read_text())
    env=torch.load(SOURCE/meta['environment']['file'],map_location='cpu',weights_only=True)
    d,t,experts=env['d'],env['truth'],env['experts']
    chosen=[frontier[r['frontier_index']] for r in rr]
    raw=np.array([r['score'] for r in rr]);action=np.array([r['controlled']-r['score'] for r in rr])
    old=np.array([r['start_baseline'] for r in rr]);oldmean=score['frontier_control_mean']
    baseline=raw+action+oldmean-old;results=[];predictions={}
    permutation=np.random.default_rng(202612011108).permutation(64)
    oldx=np.stack((action,oldmean-old),1);ov=[];bv=[]
    for test in np.array_split(permutation,4):
        train=np.setdiff1d(np.arange(64),test);coef=coefficients(raw[train],oldx[train])
        ov.append(float((raw[test]+oldx[test]@coef).var(ddof=1)))
        bv.append(float(baseline[test].var(ddof=1)))
    results.append(dict(updates=0,kind='retune_existing_control',coefficients=coefficients(raw,oldx).tolist(),
        fourfold_variance_ratio=sum(ov)/sum(bv),fold_ratios=[a/b for a,b in zip(ov,bv)]))
    for updates in (32,128):
        tick=time.perf_counter();p=predict(chosen,d,t,experts,updates);predictions[str(updates)]=p.tolist()
        for kind in ('replace','add'):
            cols=[action,-p] if kind=='replace' else [action,oldmean-old,-p]
            x=np.stack(cols,1);ratios=[];variances=[];references=[]
            for test in np.array_split(permutation,4):
                train=np.setdiff1d(np.arange(64),test);coef=coefficients(raw[train],x[train])
                # Constants do not affect within-fold variance. The full exact
                # mean would be required before using this as a score.
                y=raw[test]+x[test]@coef
                variances.append(float(y.var(ddof=1)));references.append(float(baseline[test].var(ddof=1)))
                ratios.append(variances[-1]/references[-1])
            results.append(dict(updates=updates,kind=kind,coefficients=coefficients(raw,x).tolist(),
                fourfold_variance_ratio=sum(variances)/sum(references),fold_ratios=ratios,
                pilot_prediction_seconds=time.perf_counter()-tick))
    result=dict(panel='N2',seat=0,policy='six2580',pilot_indices=[0,63],first_independent_index=64,
        rows=results,predictions=predictions,seconds=time.perf_counter()-start,
        note='Variance pilot only, not a score. Source/refit indices0:64 share random numbers; validate only fresh draws64 onward. No model fitting, no policy changes.')
    atomic(OUT/'game_control_pilot.json',result)
    if full:
        p=predict(frontier,d,t,experts,128);m=np.array([r['mass'] for r in frontier]);m/=m.sum()
        result.update(exact_frontier_mean=float(m@p),frontiers=len(frontier),total_seconds=time.perf_counter()-start)
        np.save(OUT/'game_control_frontier.npy',p)
        atomic(OUT/'game_control_pilot.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='predictions'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');main(p.parse_args().full)
