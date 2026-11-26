"""Check stability/feasibility after the first learned correction, not just CALL."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model
from scripts.pbs_sog import SOGSearch,BatchedSOGLeaf
from scripts.run_pbs_sog import history_for,atomic
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'neural_teacher_status.json',v)
    with (OUT/'neural_teacher_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
@torch.no_grad()
def main(a):
    d,t,c=setup();rows=torch.load(OUT/'labels.pt',map_location='cpu',weights_only=False);groups={}
    for r in rows:groups.setdefault((r['last'],r['actor']),[]).append(r)
    for tag in a.models.split(','):
        state=torch.load(OUT/f'{tag}.pt',map_location='cpu',weights_only=False);net=model(d,t,c,state['arch'],state=state['model'])
        for wanted in (20,38,52):
            key=min((k for k,v in groups.items() if len(v)>=8),key=lambda k:abs(k[0]-wanted));bb=groups[key][:8]
            x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
            weights=torch.cat(net.marginals(x,y),1)/2;last=torch.full((len(x),),key[0],device=d.device)
            base=torch.cat(net.call_values(last,x,y,key[1]),1);prior=None
            fused=BatchedSOGLeaf(net,last,key[1],16384);ordinary=net.counterfactual(last,x,y,key[1])
            for seat in (0,1):
                fused.slot=seat;got=fused.value(x,y,seat)
                torch.testing.assert_close(got,ordinary[seat],rtol=3e-4,atol=3e-10)
            del fused,ordinary,got
            for updates in (512,2048):
                tic=time.perf_counter();q=SOGSearch(d,t,net,updates=updates).solve(history_for(*key),x,y)
                value=torch.cat(q.labels(),1);mass=(y@d.T,x@d)
                avg=torch.cat([q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)],1)
                vi=value[:,key[1]*len(d):(key[1]+1)*len(d)];bc=base[:,key[1]*len(d):(key[1]+1)*len(d)];ww=weights[:,key[1]*len(d):(key[1]+1)*len(d)]*2
                log(stage='neural_teacher',model=tag,last=key[0],actor=key[1],updates=updates,seconds=time.perf_counter()-tic,
                    zero_sum_error=float((value*weights).sum(1).abs().mean()),
                    average_policy_difference=float(((value-avg).square()*weights).sum(1).mean().sqrt()),
                    call_floor_violation=float(((bc-vi).clamp_min(0)*ww).sum(1).mean()),
                    changed_from_512=None if prior is None else float(((value-prior).square()*weights).sum(1).mean().sqrt()),
                    local_frozen_leaf_gap=q.metrics['entered_leaf_game_gap_mean'])
                prior=value.clone();del q;gc.collect();torch.cuda.empty_cache()
        del net;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',default='small_211101,small_expanded_211101')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
