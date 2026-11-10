"""Depth-two opening with oracle or neural leaves; matched terminal deployment."""
import argparse,json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_hidden import realization_contribution
from scripts.pbs18_matched_oracle import MatchedOracle,conditional_error
from scripts.pbs18_value_v2 import load_value_model


def main(a):
    torch.set_num_threads(1);torch.manual_seed(117)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    def log(**row):
        row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**row)
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        tmp=out/'status.tmp';tmp.write_text(json.dumps(row,indent=2));tmp.replace(out/'status.json')
    log(kind='configuration',config=vars(a),mixture='all iterates, exact own-reach weighting',action_smoothing=0)
    d,t,c=game18('cuda');full=Tree(d,t,-1,0);trunk=Tree(d,t,-1,0,depth=2)
    root=d.new_full((1,10),.1)
    oracle=MatchedOracle(full,trunk,updates=a.teacher_updates,max_updates=a.teacher_max,
                         tolerance=a.teacher_tolerance,log=log)
    net=load_value_model(a.model,d,t,c)
    start=time.perf_counter();total=torch.zeros_like(full.uniform);history=[];labels=[]
    selected=[v for v in (8,32,64,128,256,512,1024) if v<=a.updates]
    if a.updates not in selected:selected.append(a.updates)
    def observer(it,p,reaches):
        complete,values=oracle.extend(p,root,root)
        total.add_(realization_contribution(full,complete,weight=it))
        ids=trunk.boundary
        prediction=net(trunk.lasts[ids],reaches[0][0,ids],reaches[1][0,ids],0)
        error=conditional_error(d,reaches[0][0,ids],reaches[1][0,ids],prediction,values)
        labels.append(dict(iteration=it,x=oracle.previous[0].cpu(),y=oracle.previous[1].cpu(),
                           v0=values[0].cpu(),v1=values[1].cpu()))
        if it in selected:
            mixed=full.normalize_strategy(total);ev=full.evaluate(mixed,root,root)
            row=dict(iteration=it,kind='policy_evaluation',seconds=time.perf_counter()-start,
                     **{k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')},
                     oracle_calls=oracle.calls,oracle_cache_hits=oracle.hits,
                     accepted_leaf_gap_max=oracle.max_gap,oracle_seconds=oracle.seconds,
                     root_updates_per_second=it/max(.001,time.perf_counter()-start),network_error_on_current_leaves=error)
            history.append(row);log(**row)
            torch.save(dict(policy=mixed.cpu(),result=row),out/f'policy_{it:04d}.pt')
            torch.save(dict(last=trunk.lasts[ids].cpu(),rows=labels),out/'queried_labels.pt')
            (out/'scores.json').write_text(json.dumps(history,indent=2))
        elif it%8==0:
            log(kind='search_progress',iteration=it,total=a.updates,seconds=time.perf_counter()-start,
                oracle_calls=oracle.calls,oracle_cache_hits=oracle.hits,network_error_on_current_leaves=error)
    # Observer's post-update query is reused by the next first-seat backup.
    # No extra solve is used to deploy a continuation at a different belief.
    trunk.solve(root,root,updates=a.updates,model=oracle if a.search_values=='oracle' else net,graph=False,compute_values=False,
                evaluate_result=False,observer=observer,observe_every=1)
    log(kind='complete',scores=history,seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='artifacts/pbs18_20261103/depth2_matched_oracle')
    p.add_argument('--model',default='artifacts/pbs18_20261103/capacity_rich/model.pt')
    p.add_argument('--updates',type=int,default=256)
    p.add_argument('--teacher-updates',type=int,default=256)
    p.add_argument('--teacher-max',type=int,default=16384)
    p.add_argument('--teacher-tolerance',type=float,default=.02)
    p.add_argument('--search-values',choices=['oracle','network'],default='oracle')
    a=p.parse_args()
    try:main(a)
    except Exception:
        import traceback
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
        (out/'failure.txt').write_text(traceback.format_exc())
        raise
