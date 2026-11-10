"""Compare average vs hidden sampled handoff from the SAME oracle opening solve."""
import os,sys,json,time
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_oracle_audit import TerminalOracle
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_hidden import realization_contribution


def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    root=Path('artifacts/pbs18_20261103/oracle_handoff');root.mkdir(exist_ok=True)
    def log(**z):
        print(json.dumps(z),flush=True)
        with (root/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
    d,t,_=game18('cuda');small=Tree(d,t,-1,0,depth=2);x=d.new_full((1,10),.1)
    oracle=TerminalOracle(d,t,128);traces=[];start=time.perf_counter()
    solved=small.solve(x,x,updates=64,model=oracle,graph=False,
        compute_values=False,evaluate_result=False,observe_every=1,
        observer=lambda it,p,r:traces.append(p.clone()))
    log(kind='opening_complete',seconds=time.perf_counter()-start,oracle_max_gap=oracle.gap_max)
    draws=np.random.default_rng(4077).choice(64,size=32,p=np.arange(1,65)/(64*65/2))
    initial=torch.cat([solved['policy']]+[traces[i] for i in draws]);del oracle,solved,traces
    tree=Tree(d,t,-1,0);xx=x.expand(33,-1)
    pi=block_policy(tree,None,xx,xx,updates=64,depth=2,exact_tail=17,mode='average',initial_block=initial)
    avg=tree.evaluate(pi[:1],x,x)
    log(kind='average',gap_percent=float(avg['gap_percent'][0]),seconds=time.perf_counter()-start)
    total=torch.zeros_like(pi[:1])
    for i in range(32):
        total+=realization_contribution(tree,pi[i+1:i+2])
        if i+1 in (1,2,4,8,16,32):
            mixed=tree.normalize_strategy(total);ev=tree.evaluate(mixed,x,x)
            log(kind='hidden_sample',seeds=i+1,gap_percent=float(ev['gap_percent'][0]),
                p1_win=float(ev['p1_win'][0]),p2_win=float(ev['p2_win'][0]),seconds=time.perf_counter()-start)
    torch.save(dict(policy=tree.normalize_strategy(total).cpu(),result={k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')}),root/'hidden_policy.pt')
    log(kind='complete')


if __name__=='__main__':main()
