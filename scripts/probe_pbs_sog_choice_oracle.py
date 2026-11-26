"""Current/average-query CFR with an exactly computable two-action leaf game.

No learned value-function inference: the fitted payoff matrices are frozen,
and each frontier value is an exact CALL-versus-matrix decision. This isolates
the effect of averaging when continuation choices change with beliefs.
"""
import argparse,gc,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.pbs_sog import SOGEngine
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue,ChoiceMatrixLeaf,ChoiceMatrixSearch
from scripts.probe_pbs_sog_avg_teachers import AvgTeacherEngine
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine,GreedyAverageChoiceEngine
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')


@torch.no_grad()
def main(a):
    if a.cpu:
        torch.set_num_threads(1);torch.manual_seed(211121)
        d=torch.rand(4,4,dtype=torch.float64);d=(d+d.T)/2
        raw=torch.rand(4,4,6,dtype=torch.float64)
        t=((raw+raw.transpose(0,1))>1).to(d)
        x=torch.rand(8,4,dtype=d.dtype);x/=x.sum(1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
        net=ChoiceMatrixValue(d,t);net.correction.normal_(std=1.);net.prepare()
        tree=GSGTree(t.shape[-1],-1,0,'cpu',2)
    else:
        from tests.test_pbs_sog_explicit_choice import test_explicit_choice_gpu_graph_matches_eager
        test_explicit_choice_gpu_graph_matches_eager()
        print(json.dumps(dict(stage='explicit_choice_graph_parity',passed=True)),flush=True)
        from scripts.benchmark_pbs_block_d1 import setup
        d,t,c=setup();state=torch.load(OUT/'matrix_choice_4000_211101.pt',map_location='cpu',weights_only=False)
        net=ChoiceMatrixValue(d,t);net.correction.copy_(state['model']['correction']);net.prepare()
        x=y=d.new_full((1,len(d)),1/len(d))
        q=ChoiceMatrixSearch(d,t,net,updates=16).solve(0,x,y);tree=q.e.tree;del q;gc.collect();torch.cuda.empty_cache()
    mass=(x*(y@d.T)).sum(1)
    for name,cls in [('current',SOGEngine),('modified_avg',AvgTeacherEngine),('explicit_leaf_cfr',ExplicitChoiceEngine),('greedy_average',GreedyAverageChoiceEngine)]:
        if a.algorithms and name not in a.algorithms.split(','):continue
        # net=None avoids constructing features/MLP. Install the exact oracle.
        e=cls(tree,d,t,len(x),graph=not a.cpu,**({'net':net} if issubclass(cls,ExplicitChoiceEngine) else {}))
        if not issubclass(cls,ExplicitChoiceEngine):e.leaf=ChoiceMatrixLeaf(net,tree.lasts[tree.boundary].expand(len(x),-1).reshape(-1),tree.actor)
        start=time.perf_counter();e.compile(x,y)
        for updates in a.budgets:
            e.advance(updates-int(e.counter));p,reach,values,br=e.inspect()
            gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/mass
            row=dict(stage='choice_oracle',algorithm=name,cpu=a.cpu,updates=updates,seconds=time.perf_counter()-start,
                frozen_leaf_gap=float(gap.mean()),max_gap=float(gap.max()),public_value=float((values[0][:,0]*x).sum()/mass.sum()),edges=tree.e)
            print(json.dumps(row),flush=True)
            with (OUT/'choice_oracle_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        e.close();del e;gc.collect()
        if not a.cpu:torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cpu',action='store_true');p.add_argument('--budgets',type=int,nargs='+',default=[128,512,2048]);p.add_argument('--algorithms',default='');main(p.parse_args())
