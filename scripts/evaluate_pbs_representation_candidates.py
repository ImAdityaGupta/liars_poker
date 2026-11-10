"""Matched cheap deployment checks; the hybrid is never used as training data."""
import os,sys,json,time,argparse,gc
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55,Opponent55
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_seat_search import SeatSearch
from scripts.pbs_representation import make_model
from scripts.pbs_representation_runtime import RepresentationSearch
from scripts.pbs69_claim_order_eval import evaluate_claim_order
from scripts.pbs_budget_precision import summarize_pools,pool_seeds
from scripts.run_pbs30 import atomic_json


def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);torch.set_num_threads(1)
    torch.set_float32_matmul_precision('high');torch.use_deterministic_algorithms(True)
    coeff=json.loads(Path(a.coefficients).read_text())['coefficients'];d,t,c=game55('cuda')
    for model in a.models:
        path=Path(model);tag=path.stem if path.stem!='checkpoint' else 'source_B18'
        folder=out/tag;folder.mkdir(exist_ok=True)
        if (folder/'result.json').exists():continue
        state=torch.load(path,map_location='cpu',weights_only=False)
        if 'model_config' in state:
            net=make_model(d,t,c,state['model_config'],state['model']).eval()
            tuning=json.loads((path.parent/f'{tag}_tuning.json').read_text())
            batches=tuning['selected_batches'];search=RepresentationSearch(d,t,net,refresh=4,batches=batches,adaptive=True)
        else:
            net=SeatValue(d,t,c).cuda().eval();net.load_state_dict(state['model']);batches=[8,16,64]
            search=SeatSearch(d,t,net,method='average',refresh=4,batches=batches,adaptive=True)
        del state;opponent=Opponent55(path=a.opponent);rows=[]
        def log(**kw):
            e=dict(candidate=tag,**kw,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
            atomic_json(out/'status.json',e);print(json.dumps(e),flush=True)
        for i,seed in enumerate(pool_seeds(a.seed,a.pools)):
            pool=folder/f'pool_{i:03d}.json'
            if pool.exists():r=json.loads(pool.read_text())
            else:
                r=evaluate_claim_order(search,opponent,128,log,updates=4096,seed=seed,coefficients=coeff,cohort_size=128)
                atomic_json(pool,r)
            assert r['complete'];rows.append(r);search.clear()
            record=summarize_pools({4096:rows},coeff)['evaluations'][0]
            record.update(candidate=tag,model=str(path),batches=batches,round=0,label='initial',training_seconds=0.,cumulative_targets=0,
                opening_updates=4096,opening_depth=2,metric='Win rate vs hybrid74k, not exploitability')
            atomic_json(folder/'progress.json',record);log(kind='candidate_evaluation_pool',result=record)
        atomic_json(folder/'result.json',record);log(kind='candidate_evaluation_complete',result=record)
        del search,net,opponent;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',required=True);p.add_argument('--pools',type=int,default=1)
    p.add_argument('--seed',type=int,default=8111031);p.add_argument('--out',default='artifacts/pbs55_representation_screen_20261110/matches')
    p.add_argument('--coefficients',default='artifacts/pbs55_seat_common_20261110/coefficients.json')
    p.add_argument('--opponent',default='artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i/average_policy')
    main(p.parse_args())
