"""Cheap independent audit of saved labels and fitted networks, no game play."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_protected_supervision import histories
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    out=Path(a.out);pack=torch.load(out/'targets.pt',map_location='cpu',weights_only=False)
    captured=torch.load(out/'captured.pt',map_location='cpu',weights_only=False)
    d,t,c=game55('cuda');data=pack['queries'];hs=histories(data)
    # Assertions use every labelled query, not a convenience subset.
    assert all(h.bit_length()-1==int(data['last'][i]) and h.bit_count()%2==int(data['actor'][i]) for i,h in enumerate(hs))
    assert bool((data['capture_iteration']<=data['source_updates']).all())
    before=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    after=torch.load(out/'fitted.pt',map_location='cpu',weights_only=False)
    results={};labels=pack['replay']['data'];validation=labels['validation']
    for name,state in (('B12',before),('refit',after)):
        net=make_model(d,t,c,state['model_config'],state['model']).eval();metrics=[]
        for begin in range(0,len(labels['last']),512):
            sl=slice(begin,begin+512);last=labels['last'][sl].cuda();actor=labels['actor'][sl].cuda()
            x,y=labels['x'][sl].cuda(),labels['y'][sl].cuda();weights=hand_weights(d,x,y)
            pred=net(last,x,y,actor);target=[labels[f'v{s}'][sl].cuda() for s in (0,1)]
            call=net.call_values(last,x,y,actor)
            net_shortfall=sum(((call[s]-pred[s]).clamp_min(0)*weights[s]).sum(1)*(actor==s) for s in (0,1))
            target_shortfall=sum(((call[s]-target[s]).clamp_min(0)*weights[s]).sum(1)*(actor==s) for s in (0,1))
            mse=sum(((pred[s]-target[s]).square()*weights[s]).sum(1) for s in (0,1))/2
            metrics.append(torch.stack((mse,net_shortfall*(last>=0),target_shortfall*(last>=0)),1).cpu())
        values=torch.cat(metrics);report={}
        for src in (0,1):
            for s in range(3):
                mask=validation&(labels['source']==src)&(labels['stratum']==s)
                if not bool(mask.any()):continue
                v=values[mask]
                report[f'source{src}/stratum{s}']=dict(rows=len(v),rmse=float(v[:,0].mean().sqrt()),
                    mean_network_call_shortfall=float(v[:,1].mean()),mean_teacher_call_shortfall=float(v[:,2].mean()))
        results[name]=report;del net
    terminal=data['teacher_kind']==0;gap=data['terminal_gap_percent'][terminal]
    result=dict(history_and_budget_checks_passed=True,results=results,
        terminal_gap_quantiles_percent=torch.quantile(gap,torch.tensor([0.,.5,.9,.99,1.])).tolist() if len(gap) else [],
        public_ply_labels=dict(sorted(__import__('collections').Counter(data['query_ply'].tolist()).items())),
        opening_frontier_labels=int((data['stratum']==0).sum()),
        note='Shortfalls are expected actor utility lost below immediate CALL, hand-weighted; lower is better. Fresh-pool held-out fit is not a playing-strength test.')
    atomic_json(out/'audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
