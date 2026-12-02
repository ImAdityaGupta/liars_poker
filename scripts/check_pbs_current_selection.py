"""Current-policy global deviation scores match a resident grown tree."""
import hashlib
import numpy as np
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_stream_engine import partition_batches
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_current_selection import selection_scores_current,current_leaf
from scripts.pbs_stream_selection import response,choose
from scripts.pbs_six_common import OUT,atomic,event


def state_hash(stream):
    digest=hashlib.sha256()
    for frames in stream.store.frames.values():
        for frame in frames.values():
            if frame is not None:digest.update(frame.payload.numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.manual_seed(291129)
    k,h=11,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    roots=[torch.rand(1,h,device='cuda')*.2 for _ in (0,1)];roots[0][0,0]=0;roots[1][0,1]=0
    plans=partition_batches(k,100,3);items=[]
    for pi,plan in enumerate(plans[:2]):
        tree=CombinatorialTree(k,plan['second'],0,'cpu',4);node=int(tree.boundary[0])
        history=plan['histories'][0]|tree.masks[node]<<(plan['second']+1)
        items.append(dict(plan=pi,batch=0,leaf=0,last=int(tree.lasts[node]),history=str(history)))
    stream=StreamingOpening(d,truth,net,*roots,target_nodes=100,max_batch=3,expansions=items)
    full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,[int(v['history']) for v in items]),d,truth,net=net,graph=False)
    # Uniform current policies guarantee nonzero deep reach. A trained tiny
    # random game can terminate entirely before ply six and make this vacuous.
    full.compile(*roots)
    before=state_hash(stream);actual=selection_scores_current(stream)
    assert before==state_hash(stream)
    mass=((roots[0]@d)*roots[1]).sum();scores=[]
    with current_leaf(full):
        for mode in range(3):
            policy=list(full.p)
            if mode:policy[mode-1],_=response(full,full.p,roots,mode-1)
            reach=full.reaches(policy,*roots)
            scores.append((((reach[0]@d)*reach[1]).sum(-1)/mass)[0].cpu().numpy())
    expected=np.zeros_like(actual);index={m:i for i,m in enumerate(full.tree.masks)};at=0
    expanded={int(i['history']) for i in items}
    for plan in plans:
        tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
        for history in plan['histories']:
            for node in tree.boundary.tolist():
                mask=history|tree.masks[node]<<(plan['second']+1)
                if mask not in expanded:expected[:,at]=[row[index[mask]] for row in scores]
                at+=1
    np.testing.assert_allclose(actual,expected,atol=3e-6,rtol=3e-4)
    items,cost,detail=choose(stream,actual,200)
    assert actual[0].sum()>0 and len(items)>0
    assert not (expanded & {int(v['history']) for v in items})
    result=dict(passed=True,max_score_error=float(abs(actual-expected).max()),selected=len(items),cost=cost)
    atomic(OUT/'current_selection_parity.json',result);event(stage='current_selection_passed',**result)


if __name__=='__main__':main()
