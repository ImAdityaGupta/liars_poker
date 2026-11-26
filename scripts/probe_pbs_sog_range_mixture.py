"""GPU gate and one complete real-game query for the new resolving summary."""
import gc,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf
from scripts.pbs_sog_range_mixture import RangeMixtureSearch,RangeMixturePolicy
from tests.test_pbs_sog_range_mixture import test_range_mixture_gpu_graph_matches_eager


@torch.no_grad()
def main():
    test_range_mixture_gpu_graph_matches_eager();d,t,c=setup();net=CallLeaf(model(d,t,c,'small'))
    s=RangeMixtureSearch(d,t,net,direct_call=True,alpha=.5,bound_mode='mean_cf',updates=32)
    uniform=d.new_full((1,len(d)),1/len(d));opening=s.solve(0,uniform,uniform,updates=128)
    for seat,history in [(0,(1<<10)|(1<<20)),(1,(1<<10)|(1<<20)|(1<<30))]:
        p=RangeMixturePolicy(s,seat,opening);row=p.tensor_probabilities([history],seat)
        assert torch.isfinite(row).all() and (row.sum(-1)-1).abs().max()<1e-5
        assert (row[:,:,1:history.bit_length()+1]==0).all()
        print(json.dumps(dict(stage='range_mixture_gate',seat=seat,seconds=p.seconds,solves=p.solves,passed=True)),flush=True)
        del p;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
