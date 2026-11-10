"""Locate receding-search degradation and isolate moving vs fixed horizon."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_search_audit import block_policy
from scripts.pbs18_value_v2 import load_value_model
from scripts.run_pbs18 import repeated_policy


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(501);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    root=Path('artifacts/pbs18_20261103/deployment_comparison');out=root/'diagnosis';out.mkdir(exist_ok=True)
    d,t,c=game18('cuda');tree=Tree(d,t,-1,0);x=d.new_full((1,10),.1)
    net=load_value_model('artifacts/pbs18_20261103/capacity_rich/model.pt',d,t,c)
    rows=[]
    def score(p,**metadata):
        ev=tree.evaluate(p,x,x);z=dict(**metadata,**{k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')})
        rows.append(z);print(json.dumps(z),flush=True)
        (out/'results.json').write_text(json.dumps(rows,indent=2))
        return z
    for depth in (4,6):
        baseline=torch.load(root/f'd{depth}_block_average_256.pt',map_location='cuda',weights_only=True)['policy']
        receding=torch.load(root/f'd{depth}_receding_average_256.pt',map_location='cuda',weights_only=True)['policy']
        root_edges=tree.levels[0]['edges']
        torch.testing.assert_close(baseline[:,root_edges],receding[:,root_edges],atol=1e-6,rtol=1e-5)
        for label,p in [('block',baseline),('receding',receding)]:
            reach=tree.reaches(p,x,x);_,q=tree.backup(p,reach,br=0)
            rootq=q[0][0,root_edges];choice=rootq.argmax(0)
            distribution=torch.zeros(tree.k,device=d.device)
            distribution.scatter_add_(0,tree.column[root_edges[choice]]-1,d.sum(1))
            row=dict(kind='P1_BR_opening',depth=depth,policy=label,
                claim_probabilities=distribution.cpu().tolist(),
                conditional_win_by_hand=(50*(1+rootq.max(0).values/(x@d.T)[0])).cpu().tolist())
            rows.append(row);print(json.dumps(row),flush=True)
        # Attribution only: these hybrids are fixed playable policies, not freshly resolved policies.
        for level in range(1,7):
            p=baseline.clone();ed=tree.levels[level]['edges'];p[:,ed]=receding[:,ed]
            score(p,kind='replace_one_level',depth=depth,action_number=level+1)
        # A completely separate original implementation verifies mapping/reach propagation.
        if depth==4:
            start=time.perf_counter()
            p=repeated_policy(tree,net,x,x,updates=256,depth=depth,exact_tail=4,batch=2048)
            error=float((p-receding).abs().max())
            row=score(p,kind='original_implementation',depth=depth,max_probability_difference=error,seconds=time.perf_counter()-start)
            assert abs(row['gap_percent']-float(tree.evaluate(receding,x,x)['gap_percent'][0]))<.002
        start=time.perf_counter()
        p=block_policy(tree,net,x,x,updates=256,depth=depth,exact_tail=4,mode='average',
                       replan_every=1,fixed_boundary=True,max_local_nodes=150000,batch=8192)
        row=score(p,kind='fixed_boundary_replanning',depth=depth,seconds=time.perf_counter()-start)
        torch.save(dict(policy=p.cpu(),result=row),out/f'd{depth}_fixed_boundary.pt')


if __name__=='__main__':main()
