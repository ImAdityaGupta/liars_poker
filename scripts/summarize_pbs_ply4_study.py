"""Paired public-history uncertainty and stronger-target checks after refits."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_protected_supervision import histories
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    out=Path(a.out)
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    nold=len(state['replay']['data']['last'])
    q=torch.load(out/'targets.pt',map_location='cpu',weights_only=False)['queries']
    hs=histories(q)
    base=torch.load(out/'baseline_errors.pt',map_location='cpu',weights_only=False)
    take=base['ids']>=nold
    qids=base['ids'][take]-nold
    baseline=base['metrics'][take,:2].mean(1).numpy()
    histogram={}
    for z in range(4):
        m=q['zone']==z
        histogram[str(z)]=dict(rows=int(m.sum()),unique_histories=len({hs[i] for i in m.nonzero().flatten().tolist()}),
            uniform=int((m & (q['query_kind']==0)).sum()),reached=int((m & (q['query_kind']==1)).sum()))
    public=[hs[i] for i in qids.tolist()]
    unique=sorted(set(public));mapping={h:i for i,h in enumerate(unique)}
    group=np.array([mapping[h] for h in public])
    rng=np.random.default_rng(141839)
    draws=rng.multinomial(len(unique),np.full(len(unique),1/len(unique)),size=2000)
    balanced=np.zeros(len(qids))
    for z in range(4):
        ids=(q['zone'][qids]==z).numpy()
        for k in (0,1):
            sub=ids & (q['query_kind'][qids].numpy()==k)
            if sub.any():balanced[sub]=1/sub.sum()
        if ids.any():balanced[ids]/=balanced[ids].sum()
    balanced/=balanced.sum()
    def contrast(value,reference):
        m=np.bincount(group,weights=balanced,minlength=len(unique))
        v=np.bincount(group,weights=balanced*value,minlength=len(unique))
        b=np.bincount(group,weights=balanced*reference,minlength=len(unique))
        delta=np.sqrt((draws@v)/(draws@m))-np.sqrt((draws@b)/(draws@m))
        return dict(balanced_rmse=float(np.sqrt(balanced@value)),
            reference_rmse=float(np.sqrt(balanced@reference)),
            rmse_difference=float(np.sqrt(balanced@value)-np.sqrt(balanced@reference)),
            public_history_bootstrap_95=np.quantile(delta,[.025,.975]).tolist())
    candidates={}
    for path in sorted(out.glob('*_errors.pt')):
        if path.name=='baseline_errors.pt':continue
        pack=torch.load(path,map_location='cpu',weights_only=False)
        assert torch.equal(pack['ids'],base['ids'])
        candidates[path.stem.removesuffix('_errors')]=pack['metrics'][take,:2].mean(1).numpy()
    comparisons={k:contrast(v,baseline) for k,v in candidates.items()}
    for seed in (141830,141831):
        key=f'fresh_ply4_{seed}'
        if key in candidates:
            comparisons[f'fresh_minus_boost_{seed}']=contrast(candidates[key],candidates[f'historical_ply4_boost_{seed}'])
    # Stronger teachers use calibration histories and never select a checkpoint.
    # These checks are diagnostics, distinct from the untouched final test.
    panels=[]
    for path in sorted(out.glob('stronger_zone*.pt')):
        p=torch.load(path,map_location='cpu',weights_only=False)
        panels.append((int(path.stem[-1]),p['queries']))
    d,t,c=game55('cuda');stronger={}
    models=[('B12',state)]
    for key in candidates:
        models.append((key,torch.load(out/f'{key}.pt',map_location='cpu',weights_only=False)))
    for name,model in models:
        net=make_model(d,t,c,model['model_config'],model['model']).eval()
        metrics=[]
        for z,p in panels:
            x,y=p['x'].cuda(),p['y'].cuda()
            pred=net(p['last'].cuda(),x,y,p['actor'].cuda())
            w=hand_weights(d,x,y)
            mse=sum(((pred[s]-p[f'v{s}'].cuda()).square()*w[s]).sum(1) for s in (0,1))/2
            metrics.append(dict(zone=z,rows=len(x),rmse=float(mse.mean().sqrt())))
        stronger[name]=metrics
        del net
    terminal=q['teacher_kind']==0
    result=dict(histogram=histogram, fresh_test_rows=len(qids),fresh_test_public_histories=len(unique),
        paired_comparisons=comparisons,stronger_panel=stronger,
        terminal_gap_quantiles_percent=torch.quantile(q['terminal_gap_percent'][terminal],torch.tensor([0.,.5,.9,1.])).tolist() if bool(terminal.any()) else [],
        caveat='Intervals cluster by public history, conditional on this one frozen network/opening collection; no claim of independent search-run uncertainty or playing strength.')
    atomic_json(out/'paired_analysis.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--launch-wait',action='store_true');p.add_argument('--wait',action='store_true')
    a=p.parse_args();out=Path(a.out)
    if a.launch_wait:
        with (out/'analysis.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--out',str(out),'--wait'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        atomic_json(out/'analysis_pid.json',dict(pid=proc.pid));print(json.dumps(dict(pid=proc.pid)))
    else:
        if a.wait:
            until=time.monotonic()+3600
            while True:
                path=out/'fit_status.json'
                if path.exists() and json.loads(path.read_text()).get('kind')=='complete':break
                if (out/'fit_failed.json').exists() or (out/'failed.json').exists():raise RuntimeError('Earlier study stage failed')
                if time.monotonic()>until:raise TimeoutError('Fit queue exceeded one-hour wait')
                time.sleep(10)
        main(a)
