"""Unseen later-B PBS check and frozen source-model context; no fitting."""
import os,sys,argparse,json,time,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_representation import make_model
from scripts.pbs55_query_learning import subset
from scripts.pbs_pipeline_research import canonical_keys
from scripts.pbs55_weighted_learning import hand_weights
from scripts.screen_pbs_representations import prepare,metrics
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.screen);torch.set_num_threads(1);torch.set_float32_matmul_precision('high')
    state,data,weights,train,val,test=prepare(Path(a.source),out);d,t,c=game55('cuda')
    later=torch.load(a.later,map_location='cpu',weights_only=False);fresh=later['data']
    # Warm models inherited weights fitted on the full source replay, including
    # older cold-run labels. Exclude those groups too, even though only B labels
    # participate in this screen's gradient updates.
    seen=set(canonical_keys(state['replay']['data']));keys=canonical_keys(fresh);unseen=torch.tensor([k not in seen for k in keys])
    fresh=subset(fresh,unseen);assert len(fresh['last'])>1000
    freshweights=fresh['count'].float();freshweights/=freshweights.sum()
    validdata=subset(data,val);validweights=weights[val];validweights/=validweights.sum()
    testdata=subset(data,test);testweights=weights[test];testweights/=testweights.sum()
    net=SeatValue(d,t,c).cuda().eval();net.load_state_dict(state['model'])
    result=dict(source_round=state['active']['round'],later_source_round=later['source_round'],later_unseen_rows=len(fresh['last']),
        later_overlap_removed=int((~unseen).sum()),overlap_scope='all 200k source replay rows, including inherited labels',
        source_model=dict(validation=metrics(net,validdata,validweights),test=metrics(net,testdata,testweights),later=metrics(net,fresh,freshweights)),candidates=[])
    del state,net;gc.collect();torch.cuda.empty_cache()
    # Check saved label consistency independently of model predictions.
    with torch.no_grad():
        sums=[]
        for begin in range(0,len(data['last']),2048):
            sl=slice(begin,begin+2048);x,y=data['x'][sl].cuda(),data['y'][sl].cuda()
            pp=hand_weights(d,x,y,0.)
            sums.append(sum((data[f'v{s}'][sl].cuda()*pp[s]).sum(1) for s in (0,1)).abs().cpu())
        z=torch.cat(sums);result['labels']=dict(zero_sum_max=float(z.max()),zero_sum_mean=float(z.mean()),zero_sum_p99=float(z.quantile(.99)))
    for path in sorted(out.glob('*_s*.pt')):
        state=torch.load(path,map_location='cpu',weights_only=False);net=make_model(d,t,c,state['model_config'],state['model']).eval()
        row=dict(candidate=path.stem,later=metrics(net,fresh,freshweights));result['candidates'].append(row)
        atomic_json(out/'transfer.json',result);print(json.dumps(dict(candidate=path.stem,later_rmse=row['later']['all']['weighted_rmse'])),flush=True)
        del state,net;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'transfer.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--screen',default='artifacts/pbs55_representation_screen_20261110')
    p.add_argument('--source',default='artifacts/pbs55_representation_source_20261110/checkpoint.pt')
    p.add_argument('--later',default='artifacts/pbs55_representation_later_B_20261110/later.pt');main(p.parse_args())
