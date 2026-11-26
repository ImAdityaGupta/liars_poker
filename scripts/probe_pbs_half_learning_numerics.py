"""Full-budget eager/graph identity and separate batching-sensitivity audit."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,fcntl,gc,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_weighted_learning import hand_weights
from scripts.run_pbs30 import atomic_json

@torch.no_grad()
def main(a):
    out=Path(a.out);lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');torch.use_deterministic_algorithms(True)
    d,t,c=game55('cuda');net=HalfCallValue(d,t,c).eval()
    state=torch.load(out/'smoke/checkpoint.pt',map_location='cpu',weights_only=False);net.load_state_dict(state['model'],strict=False);del state
    q=torch.load(out/'smoke/latest_capture.pt',map_location='cpu',weights_only=False)['queries']
    keys=2*q['last']+q['actor'];valid=q['last']<40
    candidates=[(int((keys==key).sum()),key) for key in keys[valid].unique().tolist()]
    _,key=max(candidates);ids=(keys==key).nonzero().flatten()[:4]
    x,y=(q[k][ids].cuda() for k in ('x','y'));tree=SharedMassTree(d,t,key//2,key%2,depth=2,shared_calls=True)
    results={};started=time.perf_counter();prefixes={}
    for graph in (False,True):
        e=SimpleLeafEngine(tree,net,len(x),mode='learned',graph=graph,refresh=4,share_graph_pool=False)
        prefixes[graph]={}
        for count in (1,4,16,64):
            short=e.run(x,y,count)
            prefixes[graph][count]={k:short[k].clone() for k in ('sampled_policy','belief_policy')}
        r=e.run(x,y,512);results[graph]={k:tuple(z.clone() for z in v) if isinstance(v,tuple) else v.clone() if torch.is_tensor(v) else v for k,v in r.items()}
        del e,r;gc.collect();torch.cuda.empty_cache()
    graph_error=max(float((results[True][k]-results[False][k]).abs().max()) for k in ('sampled_policy','belief_policy'))
    prefix_errors={count:{k:float((prefixes[True][count][k]-prefixes[False][count][k]).abs().max()) for k in ('sampled_policy','belief_policy')} for count in (1,4,16,64)}
    atomic_json(out/'numerical_prefixes.json',dict(prefix_errors=prefix_errors,graph_error512=graph_error))
    print(json.dumps(dict(prefix_errors=prefix_errors,graph_error512=graph_error)),flush=True)
    assert graph_error<1e-5,graph_error
    independent=[]
    for i in range(len(x)):
        e=SimpleLeafEngine(tree,net,1,mode='learned',graph=True,refresh=4,share_graph_pool=False)
        r=e.run(x[i:i+1],y[i:i+1],512);independent.append(tuple(v.clone() for v in r['values']));del e,r
        gc.collect();torch.cuda.empty_cache()
    error=[];weights=hand_weights(d,x,y)
    for seat in (0,1):
        v=torch.cat([r[seat] for r in independent]);diff=v-results[True]['values'][seat]
        error.append(dict(weighted_rmse=float((diff.square()*weights[seat]).sum(-1).mean().sqrt()),max_abs=float(diff.abs().max())))
    result=dict(last=key//2,actor=key%2,rows=len(x),updates=512,graph_max_policy_error=graph_error,batch_sensitivity=error,
        seconds=time.perf_counter()-started,scope='Implementation identity plus numerical sensitivity; not a full-game strength certificate')
    atomic_json(out/'numerical_gate.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
