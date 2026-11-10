"""Compare fitted heads against the same independent, freshly re-solved PBSs."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_pipeline_runtime import load_research_model
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json


@torch.no_grad()
def main():
    import fcntl
    root=Path('artifacts/pbs55_pipeline_20261109')
    with Path('artifacts/pbs18_20261103/owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
        d,t,c=game55('cuda');sel=torch.load(root/'teachers/selected.pt',map_location='cpu',weights_only=False)
        ids={int(v):i for i,v in enumerate(sel['replay_ids'])};data=sel['data']
        xv,yv=data['x'].to(d.device),data['y'].to(d.device);w=hand_weights(d,xv,yv)
        teacher=[torch.full_like(xv,float('nan')) for _ in (0,1)]
        for path in (root/'teachers').glob('teacher_*_r4_u4096.pt'):
            z=torch.load(path,map_location='cpu',weights_only=False);ix=[ids[int(i)] for i in z['replay_ids']]
            for s in (0,1):teacher[s][ix]=z['values'][s].to(d.device)
        assert all(bool(torch.isfinite(v).all()) for v in teacher)
        result=[]
        for arm in ('baseline','cold_call','cold_all','cold_all_residual','warm_all'):
            if arm=='baseline':
                state=torch.load('artifacts/pbs55_fresh_data_20261108/round0043.pt',map_location='cpu',weights_only=False)
                net=BoundedCompactValue(d,t,c).to(d.device).eval();net.load_state_dict(state['model'])
            else:net,state=load_research_model(root/f'model_{arm}.pt',d,t,c)
            pred=net(data['last'].to(d.device),xv,yv,data['actor'].to(d.device));metrics={}
            for key,mask in (('all',torch.ones(len(xv),dtype=torch.bool)),('early',data['last']<23),('middle',(data['last']>=23)&(data['last']<46)),('late',data['last']>=46)):
                mask=mask.to(d.device)
                metrics[key]=dict(rows=int(mask.sum()),rmse=[float(((pred[s]-teacher[s]).square()*w[s]).sum(1)[mask].mean().sqrt()) for s in (0,1)])
            result.append(dict(arm=arm,metrics=metrics));del net,state
        atomic_json(root/'fresh_teacher_scores.json',dict(results=result,note='Equal-row stratified held-out PBS probe; common round43/4096 teacher, not exact ground truth.'))
        print(result,flush=True)


if __name__=='__main__':main()
