"""Fit one common fixed-seat/no-sqrt starting model from round28 predictions."""
import os,sys,json,time,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_pipeline_runtime import load_research_model
from scripts.pbs55_query_learning import Replay,FIELDS
from scripts.pbs55_weighted_learning import fit_weighted
from scripts.run_pbs30 import save,atomic_json

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('high');torch.manual_seed(8111001)
    d,t,c=game55('cuda');teacher,_=load_research_model(a.model,d,t,c)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    replay=Replay();replay.load_state_dict(state['replay']);source_round=state['active']['round'];del state
    data={k:replay.data[k].clone() for k in FIELDS}
    def log(**kw):
        atomic_json(out/'status.json',dict(**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        print(json.dumps(kw),flush=True)
    with torch.no_grad():
        for begin in range(0,len(data['last']),1024):
            s=slice(begin,begin+1024)
            v=teacher(data['last'][s].cuda(),data['x'][s].cuda(),data['y'][s].cuda(),data['actor'][s].cuda())
            for seat in (0,1):data[f'v{seat}'][s]=v[seat].cpu()
    del teacher;torch.cuda.empty_cache()
    net=SeatValue(d,t,c).cuda();optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    if a.continue_fit:
        previous=torch.load(out/'initial.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(previous['model']);optimizer.load_state_dict(previous['optimizer']);del previous
    fit=fit_weighted(net,optimizer,[data],steps=a.steps,lr=1e-4,sampling_weights=replay.weights(source_round),
        validation_mask=replay.data['validation'],diagnostics=True,log=log)
    replay.data['birth']-=source_round
    result=dict(model=net.state_dict(),optimizer=optimizer.state_dict(),replay=replay.state_dict(),
        architecture='fixed_seat_no_sqrt',width=512,source_round=source_round,fit=fit,
        source_model=a.model,source_checkpoint=a.checkpoint,
        note='Teacher predictions used only to migrate representation. Replay retains original search labels; both arms get identical state.')
    save(out/'initial.pt',result);atomic_json(out/'ready.json',{k:v for k,v in result.items() if k not in ('model','optimizer','replay')})
    log(kind='ready',fit=fit)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/pbs55_seat_common_20261110')
    p.add_argument('--model',default='artifacts/pbs55_cold_features_20261109/round0028.pt')
    p.add_argument('--checkpoint',default='artifacts/pbs55_cold_features_20261109/checkpoint.pt')
    p.add_argument('--steps',type=int,default=16000);p.add_argument('--continue-fit',action='store_true');main(p.parse_args())
