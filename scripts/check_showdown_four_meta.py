"""Real 2v5 correctness checks and short stratified GPU performance sweeps."""
import argparse
from pathlib import Path
import sys
import time
import gc
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import (Game,D1Oracle,FourCFR,load,rollout,
    exact_call_values,write_json,public_histories)
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
    g=Game(load(a.root/'baseline'));results=dict(hands=list(map(len,g.hands)),pairs=len(g.pairs),histories=len(g.public),sweep=[])
    assert results['hands']==[21,246] and results['pairs']==4896
    for seat in (0,1):
        oracle=D1Oracle(g.policy,seat);ref=BatchedLimitedBestResponse(g.policy)
        histories=[(1,7,20,52),(4,12,41,60)] if seat==0 else [(1,7,20,40,52),(4,12,41,55,60)]
        hh=g.history(torch.tensor(histories,device=g.device))
        choices=oracle.rows(hh).cpu().numpy();error=0.
        for i,history in enumerate(histories):
            hid=sum(1<<c for c in history);hands=np.arange(len(g.hands[seat]))
            actions,values=ref._depth_one_values_for_hands(hid,hands,seat)
            cols={ref.rules.action_column(c):j for j,c in enumerate(actions)}
            jj=np.array([cols[int(c)] for c in choices[i]])
            error=max(error,float(np.max(np.abs(values[np.arange(len(hands)),jj]-values.max(1)))))
        assert error<3e-6,(seat,error)
        results[f'oracle_{seat}_value_error']=error
        del ref,oracle;gc.collect();torch.cuda.empty_cache()
    tail=g.public[g.public[:,-1]==g.k-1][::2000][:4]
    rolled=rollout(g,tail,replicas=2)
    np.testing.assert_array_equal(rolled,exact_call_values(g,tail,1))
    results['terminal_exact']=True
    # Stratified last claims and full hand-pair enumeration, not late-only timing.
    indices=np.linspace(0,len(g.public)-1,33,dtype=int)[1:-1]
    selected=g.public[indices]
    for mode in ('selfplay','d1_p1','d1_p2'):
        seat=None if mode=='selfplay' else int(mode[-1])-1
        oracle=None if seat is None else D1Oracle(g.policy,1-seat)
        for roots in ([1,4] if a.quick else [1,4,16,32]):
            if oracle:oracle.cache.clear()
            torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
            count=0
            for begin in range(0,min(len(selected),8 if a.quick else len(selected)),roots):
                h=selected[begin:begin+roots]
                values=rollout(g,h,replicas=8,oracle=oracle,seed=17+begin)
                assert np.isfinite(values).all() and abs(values).max()<=1.00001
                count+=len(h)
            torch.cuda.synchronize();seconds=time.perf_counter()-start
            row=dict(mode=mode,root_batch=roots,histories=count,seconds=seconds,
                     histories_per_second=count/seconds,projected_active_hours=len(g.public)*seconds/count/3600,
                     peak_gib=torch.cuda.max_memory_allocated()/2**30)
            results['sweep'].append(row);print(row,flush=True);write_json(a.root/'benchmark.json',results)
        del oracle;gc.collect();torch.cuda.empty_cache()
    class FakeStore:
        options=3
        def lookup(self,public,pair,last):
            v=g.terminal(last,pair,0)
            return torch.stack((v,-v,v*.5),1)
    for target in (0,1):
        s=FourCFR(g,FakeStore(),target)
        times=[]
        for deals in ([64,256] if a.quick else [256,1024,4096]):
            row=s.update(deals,microbatch=min(deals,256));times.append(row);print('CFR',target,row,flush=True)
        results[f'cfr_p{target+1}']=times
        for d in range(4):assert torch.isfinite(s.regret[d]).all()
        checkpoint=a.root/f'smoke_p{target+1}.pt';s.checkpoint(checkpoint)
        s.export(a.root/f'smoke_p{target+1}',a.root/'baseline')
        restored=load(a.root/f'smoke_p{target+1}')
        eval_engine=Game(restored)
        score=eval_engine.sample_scores(games=16,seed=7,trajectory_batch_size=16)
        assert np.isfinite(score).all();results[f'smoke_p{target+1}_score']=score.mean(0).tolist()
        del eval_engine,restored,s;gc.collect();torch.cuda.empty_cache()
        # Only smoke checkpoint scratch, explicitly created by this script.
        checkpoint.unlink()
    results['passed']=True;write_json(a.root/'benchmark.json',results)


if __name__=='__main__':main()
