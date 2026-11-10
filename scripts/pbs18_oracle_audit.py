"""Check shallow search against accurate terminal leaf oracles on late subgames."""
import os,sys,json,time,argparse
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_value_v2 import valid_range,load_value_model
from scripts.pbs18_hidden import realization_contribution


class TerminalOracle:
    supports_cuda_graph=False
    def __init__(self,d,t,updates=256):
        self.d=d;self.t=t;self.updates=updates;self.trees={};self.calls=0;self.cache={};self.gap_max=0.
    @torch.no_grad()
    def __call__(self,last,x,y,actor):
        x=valid_range(x);y=valid_range(y);out=[torch.empty_like(x),torch.empty_like(y)]
        for l in last.unique().tolist():
            mask=last==l;key=(l,actor)
            if key not in self.trees:self.trees[key]=Tree(self.d,self.t,l,actor)
            from scripts.pbs18_terminal_gpu import solve_terminal
            ev=solve_terminal(self.trees[key],x[mask],y[mask],updates=self.updates,cache=self.cache)
            self.gap_max=max(self.gap_max,float(ev['gap_percent'].max()))
            for s in (0,1):out[s][mask]=ev['br_values'][s]
        self.calls+=1
        if self.calls%16==0:
            print(json.dumps(dict(kind='oracle_progress',calls=self.calls,
                oracle_max_gap=self.gap_max)),flush=True)
        return out


def main(a):
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    d,t,c=game18('cuda');net=load_value_model(a.model,d,t,c)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for actor in ((0,) if a.early else (0,1)):
        tree=Tree(d,t,-1 if a.early else 11,actor);x=d.new_full((1,10),.1)
        if not a.early:
            reference=tree.solve(x,x,updates=1024)
            print(json.dumps(dict(actor=actor,kind='reference',gap=float(reference['gap_percent'][0]))),flush=True)
        for kind,model in [('neural',net),('oracle',TerminalOracle(d,t,a.oracle_updates))]:
            start=time.perf_counter()
            pi=block_policy(tree,model,x,x,updates=a.search_updates,depth=2,exact_tail=17 if a.early else 4,mode='average')
            ev=tree.evaluate(pi,x,x)
            row=dict(actor=actor,kind=kind,seconds=time.perf_counter()-start,
                     gap_percent=float(ev['gap_percent'][0]),calls=getattr(model,'calls',0),
                     oracle_max_gap=getattr(model,'gap_max',None),early=a.early)
            print(json.dumps(row),flush=True)
            with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--model',default='artifacts/pbs18_20261103/iterative/round03/model.pt')
    ap.add_argument('--out',default='artifacts/pbs18_20261103/oracle_audit')
    ap.add_argument('--early',action='store_true');ap.add_argument('--oracle-updates',type=int,default=128)
    ap.add_argument('--search-updates',type=int,default=64)
    main(ap.parse_args())
