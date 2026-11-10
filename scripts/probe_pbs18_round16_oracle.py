"""Compare saved oracle labels and fresh network-search queries, without fitting."""
import json,os,sys,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_value_v2 import load_value_model,valid_range
from scripts.pbs18_matched_oracle import MatchedOracle,conditional_error


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(117)
    out=Path('artifacts/pbs18_20261104/oracle_network_probe');out.mkdir(exist_ok=True)
    def log(**z):
        print(json.dumps(z),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
    d,t,c=game18('cuda')
    saved=torch.load('artifacts/pbs18_20261103/depth2_matched_oracle/queried_labels.pt',map_location='cpu',weights_only=True)
    x=torch.cat([r['x'] for r in saved['rows']]).cuda();y=torch.cat([r['y'] for r in saved['rows']]).cuda()
    target=tuple(torch.cat([r[k] for r in saved['rows']]).cuda() for k in ('v0','v1'))
    last=saved['last'].repeat(len(saved['rows'])).cuda()
    models={r:load_value_model(f'artifacts/pbs18_20261104/block_learning/round{r:02d}/model.pt',d,t,c) for r in (0,5,16)}
    old=[]
    for rnd,net in models.items():
        parts=[net(last[b:b+2048],x[b:b+2048],y[b:b+2048],0) for b in range(0,len(x),2048)]
        pred=tuple(torch.cat([p[s] for p in parts]) for s in (0,1))
        score=dict(round=rnd,rows=len(x),**conditional_error(d,x,y,pred,target));old.append(score)
        log(kind='saved_oracle_labels',**score)
    full=Tree(d,t,-1,0);trunk=Tree(d,t,-1,0,depth=2);root=d.new_full((1,10),.1);queries=[]
    def observe(it,p,reach):
        if it in (8,32,64,128,256):
            ids=trunk.boundary
            queries.append(dict(iteration=it,x=valid_range(reach[0][0,ids]).clone(),y=valid_range(reach[1][0,ids]).clone()))
    trunk.solve(root,root,updates=256,model=models[16],compute_values=False,evaluate_result=False,
                observer=observe,observe_every=1)
    oracle=MatchedOracle(full,trunk,log=log);fresh=[];labels=[]
    for query in queries:
        start=time.perf_counter();xx,yy=query['x'],query['y'];ll=trunk.lasts[trunk.boundary]
        values=oracle(ll,xx,yy,0)
        errors={str(r):conditional_error(d,xx,yy,net(ll,xx,yy,0),values) for r,net in models.items()}
        score=dict(iteration=query['iteration'],rows=len(xx),seconds=time.perf_counter()-start,
                   max_accepted_gap=max(z['gap_max'] for z in oracle.last_quality.values()),errors=errors)
        fresh.append(score);log(kind='fresh_network_queries',**score)
        labels.append(dict(iteration=query['iteration'],last=ll.cpu(),x=xx.cpu(),y=yy.cpu(),
                           v0=values[0].cpu(),v1=values[1].cpu()))
    torch.save(labels,out/'fresh_labels.pt')
    summary=dict(saved_oracle_distribution=old,fresh_round16_distribution=fresh,
                 oracle_seconds=oracle.seconds,oracle_calls=oracle.calls)
    (out/'summary.json').write_text(json.dumps(summary,indent=2));log(kind='complete',summary=summary)


if __name__=='__main__':main()
