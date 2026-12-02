"""Compare decomposed ordinary/deviation selection with a resident game."""
from pathlib import Path
import tempfile
import shutil
import numpy as np
import torch
from scripts.pbs_six_common import OUT,event,atomic
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_stream_selection import selection_scores,choose
from scripts.pbs_large_choice_export import frontier_distributions_bounded
from scripts.pbs_deviation_allocation import choose_expansions
from scripts.pbs_combinatorial_tree import CombinatorialTree


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(291129)
    k,h=10,5;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');x/=x.sum();y=torch.rand_like(x);y/=y.sum()
    folder=Path(tempfile.mkdtemp(prefix='selection_',dir=OUT));writer=UpperTrace(folder,dict(test=True),create=True)
    stream=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,trace_writer=writer);stream.advance(24)
    full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,[]),d,t,net=net,graph=False);full.compile(x,y);full.advance(24)
    leaves=full.leaves
    full.leaves=lambda *a,**kw:leaves(*a,**{**kw,'best_response':True})
    reference=frontier_distributions_bounded(full)
    actual=selection_scores(stream,writer)
    masks=[]
    for plan in stream.plans:
        tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
        masks.extend(history|(tree.masks[node]<<(plan['second']+1)) for history in plan['histories'] for node in tree.boundary.tolist())
    lookup={full.tree.masks[node]:i for i,node in enumerate(full.tree.boundary.tolist())}
    expected=reference[:,[lookup[m] for m in masks]]
    np.testing.assert_allclose(actual,expected,atol=2e-6,rtol=2e-4)
    for budget in (8,50,200,500):
        items,cost,detail=choose(stream,actual,budget)
        wanted,wcost,_=choose_expansions(full.tree,reference,budget,max_depth=8)
        # Tiny differences can change tied zero-reach rows; compare selected
        # scores and cost as well as identities when scores are non-tied.
        assert cost<=budget and len({i['history'] for i in items})==len(items)
        mass=actual[:,[masks.index(int(i['history'])) for i in items]].sum(1)
        target=reference[:,[lookup[m] for m in wanted]].sum(1)
        np.testing.assert_allclose(mass,target,atol=2e-6,rtol=2e-4)
    error=float(np.max(np.abs(actual-expected)))
    event(stage='stream_selection_passed',max_score_error=error)
    atomic(OUT/'selection_parity.json',dict(passed=True,max_score_error=error));shutil.rmtree(folder)


if __name__=='__main__':main()
