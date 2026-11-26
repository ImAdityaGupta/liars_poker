"""Separate posterior versus counterfactual errors and check inference parity."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_broad_avg import PersistentLeaf
from scripts.pbs_ply4_study_analysis import public_fold
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main(a):
    out=Path(a.out);strong=out/'strong_early'
    lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    weak=torch.load(out/'targets.pt',map_location='cpu',weights_only=False)['queries']
    q=torch.load(strong/'targets.pt',map_location='cpu',weights_only=False)['queries']
    assert torch.equal(q['history_lo'],weak['history_lo']) and torch.equal(q['x'],weak['x'])
    d,t,c=game55('cuda')
    state=torch.load('artifacts/pbs_strong_B_20261112/checkpoint.pt',map_location='cpu',weights_only=False,mmap=True)
    net=make_model(d,t,c,state['model_config'],state['model']).eval()
    x,y=q['x'].cuda(),q['y'].cuda();last,actor=q['last'].cuda(),q['actor'].cuda()
    predictions=net(last,x,y,actor)
    target=tuple(q[f'v{s}'].cuda() for s in (0,1));previous=tuple(weak[f'v{s}'].cuda() for s in (0,1))
    folds=public_fold(q['history_lo'],q['history_hi']).cuda()
    masks={'all':torch.ones(len(x),device='cuda',dtype=torch.bool),'final_test':folds==1,'early':q['zone'].cuda()==0,'early_test':(q['zone'].cuda()==0)&(folds==1)}
    errors={}
    for floor in (0.,.1,1.):
        w=hand_weights(d,x,y,floor)
        report={}
        for label,mask in masks.items():
            if not bool(mask.any()):continue
            report[label]=dict(rows=int(mask.sum()),
                teacher_drift_seat_rmse=[float(((target[s]-previous[s]).square()*w[s]).sum(1)[mask].mean().sqrt()) for s in (0,1)],
                network_seat_rmse=[float(((predictions[s]-target[s]).square()*w[s]).sum(1)[mask].mean().sqrt()) for s in (0,1)])
        errors[str(floor)]=report
    features=net.features(last,x,y,actor);fitted=net.from_features(*features)
    leaf=PersistentLeaf(net,last,0,chunk=16384)
    served=leaf(x,y)
    masses=(y@d.T,x@d)
    cf_expected=tuple(predictions[s]*masses[s] for s in (0,1))
    parity=dict(cached_fitting_max_error=max(float((fitted[s]-predictions[s]).abs().max()) for s in (0,1)),
        grouped_search_cf_max_error=max(float((served[s]-cf_expected[s]).abs().max()) for s in (0,1)))
    assert parity['cached_fitting_max_error']<1e-5
    assert parity['grouped_search_cf_max_error']<1e-6
    result=dict(errors_by_hand_weight_floor=errors,inference_parity=parity,
        caveat='Floor 0 weights actual blocker-corrected posterior hands; floor 1 removes own likelihood for counterfactual coverage. Counterfactual errors still matter to search.')
    atomic_json(out/'target_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
