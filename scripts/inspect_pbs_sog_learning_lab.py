"""Small numerical/coverage report for the saved learning laboratory."""
import argparse,collections,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,FitData
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
@torch.no_grad()
def main():
    d,t,c=setup();rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,'small');data=FitData(net,rows);h=len(d);indices=data.valid
    result=dict(rows=len(rows),train=len(data.train),valid=len(indices),histories=len({r['history'] for r in rows}),
        plies=dict(collections.Counter(r['ply'] for r in rows)),last=dict(collections.Counter(r['last'] for r in rows)),models={})
    masks={f'ply_{p}':torch.tensor([i for i in indices.cpu().tolist() if rows[i]['ply']==p],device=d.device) for p in sorted({r['ply'] for r in rows})}
    masks.update({f'claim_{lo}_{lo+11}':torch.tensor([i for i in indices.cpu().tolist() if lo<=rows[i]['last']<lo+12],device=d.device) for lo in range(0,69,12)})
    def extra(pred):
        idx=torch.arange(len(rows),device=d.device);actor=data.actor
        pp=pred.reshape(-1,2,h)[idx,actor];base=data.baseline.reshape(-1,2,h)[idx,actor]
        target=data.target.reshape(-1,2,h)[idx,actor];w=data.posterior.reshape(-1,2,h)[idx,actor]*2
        e=(pred-data.target).square();floor=(base-pp).clamp_min(0)
        return dict(acting_call_floor_violation_mean=float((floor[indices]*w[indices]).sum(1).mean()),
            target_call_floor_violation_mean=float(((base-target).clamp_min(0)[indices]*w[indices]).sum(1).mean()),
            slices={k:dict(n=len(ids),weighted_rmse=float((e[ids]*data.posterior[ids]).sum(1).mean().sqrt())) for k,ids in masks.items() if len(ids)})
    result['baseline']=dict(metrics=data.metrics(net),**extra(data.baseline))
    from scripts.pbs_half_call_baseline import grouped_best_action_then_call
    one=torch.cat([torch.cat(grouped_best_action_then_call(d,net.call_payoff,data.last[ix],data.x[ix],data.y[ix],data.actor[ix]),1)
                   for ix in torch.arange(len(rows),device=d.device).split(64)])
    half=.5*(one+data.baseline)
    result['half_baseline']=dict(weighted_rmse=float(((half[indices]-data.target[indices]).square()*data.posterior[indices]).sum(1).mean().sqrt()),**extra(half))
    for path in sorted(OUT.glob('*_21110[12].pt')):
        state=torch.load(path,map_location='cpu',weights_only=False);net=model(d,t,c,state['arch'],state=state['model'])
        pred=torch.cat([data.predict(net,ix) for ix in torch.arange(len(rows),device=d.device).split(256)])
        result['models'][path.stem]=dict(metrics=data.metrics(net),**extra(pred))
        raw=net.trunk(data.f)+data.baseline
        centered=raw-(raw*data.posterior).sum(1,keepdim=True)
        sat=centered.abs()>1
        bad=(pred-data.target).abs()>.1
        result['models'][path.stem]['saturation']=dict(
            train_mass=float((sat[data.train]*data.posterior[data.train]).sum(1).mean()),
            train_bad_mass=float(((sat&bad)[data.train]*data.posterior[data.train]).sum(1).mean()),
            valid_mass=float((sat[indices]*data.posterior[indices]).sum(1).mean()),
            valid_bad_mass=float(((sat&bad)[indices]*data.posterior[indices]).sum(1).mean()))
        del net,pred;gc.collect();torch.cuda.empty_cache()
    (OUT/'fit_inspection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
