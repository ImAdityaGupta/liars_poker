"""Finite simultaneous-CFR gate/timing/target experiment, no production mutation."""
import gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog import SOGSearch,BatchedSOGLeaf
from scripts.pbs_sog_simultaneous import SimultaneousSearch,SimultaneousEngine,PairLeaf
from scripts.pbs_gsg_search import GSGTree
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'simultaneous_status.json',v)
    with (OUT/'simultaneous_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
@torch.no_grad()
def main():
    d,t,c=setup();state=torch.load(OUT/'small_expanded_211101.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,state['arch'],state=state['model']);rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False);groups={}
    for r in rows:groups.setdefault((r['last'],r['actor']),[]).append(r)
    for wanted in (20,38):
        key=min((k for k,v in groups.items() if len(v)>=8),key=lambda k:abs(k[0]-wanted))
        bb=groups[key][:8];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
        last=torch.full((len(x),),key[0],device=d.device);pair=PairLeaf(net,last,key[1],16384);normal=BatchedSOGLeaf(net,last,key[1],16384)
        for seat in (0,1):
            normal.slot=seat;v=normal.value(x,y,seat);got=pair.value(x,y,seat)
            torch.testing.assert_close(v,got,rtol=0,atol=0)
        log(stage='paired_leaf_bit_exact',last=key[0],actor=key[1]);del pair,normal,v,got;gc.collect();torch.cuda.empty_cache()
        if wanted==20:
            policies=[];targets=[]
            for graph in (False,True):
                tree=GSGTree(t.shape[-1],52,0,d.device,2);e=SimultaneousEngine(tree,d,t,2,net=net,graph=graph)
                e.compile(x[:2],y[:2]);e.advance(16);p,_,_,_=e.inspect()
                policies.append([v.cpu().clone() for v in p]);targets.append([v.cpu().clone() for v in e.value_sum]);e.close();del e,p;gc.collect();torch.cuda.empty_cache()
            for s in (0,1):
                torch.testing.assert_close(policies[0][s],policies[1][s],rtol=3e-5,atol=3e-6)
                torch.testing.assert_close(targets[0][s],targets[1][s],rtol=3e-5,atol=3e-7)
            log(stage='graph_parity_passed')
        weights=torch.cat(net.marginals(x,y),1)/2;previous={}
        for name,cls,budget in [('alternate',SOGSearch,512),('simultaneous',SimultaneousSearch,512),('simultaneous',SimultaneousSearch,1024)]:
            tic=time.perf_counter();q=cls(d,t,net,updates=budget).solve(history_for(*key),x,y);v=torch.cat(q.labels(),1)
            data=dict(stage='teacher',algorithm=name,last=key[0],actor=key[1],updates=budget,seconds=time.perf_counter()-tic,
                local_frozen_leaf_gap=q.metrics['entered_leaf_game_gap_mean'],zero_sum_error=float((v*weights).sum(1).abs().mean()),
                change_from_512=None if name not in previous else float(((v-previous[name]).square()*weights).sum(1).mean().sqrt()))
            previous[name]=v.clone();log(**data);del q;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')
if __name__=='__main__':
    try:main()
    except Exception:log(stage='failed',error=traceback.format_exc());raise
