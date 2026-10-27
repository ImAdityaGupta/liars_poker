"""Best P2 first reply to fixed P1 tables, followed by one frozen D1 column.

The objective sums over P1 hands using chance and opening reach. P2 chooses
using its own hand and the public opening, never P1's private hand.
"""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_neural_suffix_policy import SuffixPolicy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.run_cfr69_nested_table_first import write_json

@torch.inference_mode()
def optimize(root,snapshot,column,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True);started=time.time()
    frozen=json.loads((root/'frozen_s.json').read_text())
    p=SuffixPolicy(frozen['suffix'],snapshot,prefix_mode='p1');e=p.engine
    pairs,w=deal_distribution(p.spec,e.hands)
    np.testing.assert_array_equal(pairs,np.load(root/'table_metadata/hand_pairs.npy'))
    mm=np.load(column,mmap_mode='r')
    assert mm.shape==(52394,len(pairs)) and mm.dtype==np.float16
    np.testing.assert_array_equal(np.load(Path(column).parent/'indices.npy'),np.arange(52394))
    h0=torch.as_tensor(pairs[:,0].astype(np.int64),device='cuda');h1=torch.as_tensor(pairs[:,1].astype(np.int64),device='cuda')
    weights=torch.as_tensor(w,device='cuda',dtype=torch.float64)
    opening,response=p.prefix.tables
    score=torch.full((69,126,70),torch.inf,device='cuda',dtype=torch.float64)
    row=0;public2=0
    for c in range(69):
        reach=weights*opening[h0,c].double()
        score[c,:,0]=0
        score[c,:,0].index_add_(0,h1,reach*torch.where(e.truth[c,h0,h1],1.,-1.).double())
        for r in range(c+1,69):
            pr=response[public2,h0].double();public2+=1
            v=torch.zeros(126,device='cuda',dtype=torch.float64)
            v.index_add_(0,h1,reach*pr[:,0]*torch.where(e.truth[r,h0,h1],-1.,1.).double())
            count=68-r
            if count:
                leaves=torch.as_tensor(np.array(mm[row:row+count],dtype=np.float32),device='cuda',dtype=torch.float64)
                weighted=leaves*reach[None]*pr[:,r+2:].T
                v.index_add_(0,h1,weighted.sum(0))
            score[c,:,r+1]=v;row+=count
        write_json(out/'progress.json',dict(status='optimizing',completed=c+1,total=69,seconds=time.time()-started))
    assert row==52394 and public2==2346
    chosen=score.argmin(2).cpu().numpy().astype(np.int16)-1
    assert np.all((chosen==-1)|(chosen>np.arange(69)[:,None]))
    np.save(out/'p2_first_optimized.npy',chosen)
    np.save(out/'p1_first_reply_values.npy',score.cpu().numpy())
    result=dict(p1_win_saved_leaf_prediction=(1+float(score.min(2).values.sum()))/2,
                seconds=time.time()-started,column=str(column),snapshot=str(snapshot),
                note='In-table optimized prediction; use independent whole-game replay for the reported score')
    write_json(out/'optimization.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ('root','snapshot','column','out'):ap.add_argument('--'+n,type=Path,required=True)
    a=ap.parse_args();torch.set_num_threads(1);print(optimize(**vars(a)))
