"""P1 scores for mu: fixed B/J/full-S, own D1, and optimized-first + own D1."""
import argparse,json,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.evaluate_cfr69_neural_suffix import play
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.run_cfr69_nested_table_first import write_json

def evaluate(root,snapshot,out,games=65536,batch=4096,only=None,early=None,seed=20268127):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((root/'frozen_s.json').read_text())
    policy=SuffixPolicy(frozen['suffix'],snapshot,prefix_mode='p1')
    pairs,w=deal_distribution(policy.spec,policy.engine.hands)
    names=['optimized_early_D1'] if early else (only.split(',') if only else ['B','J','S','D1'])
    saved=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
    paths={'B':'artifacts/cfr69_opening_rollout_bench_20261020/base_policy',
           'J':'artifacts/cfr69_opening_rollout_bench_20261020/j_policy'}
    for name in names:
        if saved.get(name,{}).get('games',0)>=games:continue
        t=time.time();br=None;other=None
        if name in ('D1','optimized_early_D1'):br=responder(policy)
        elif name=='S':other=SuffixPolicy(frozen['suffix'],root/'seed_s',frozen['p2_tables'])
        else:other=BatchedOpeningRollout(paths[name],'cuda')
        original=policy.engine._response_actions
        if early:
            choices=torch.as_tensor(np.load(early).astype(np.int64),device='cuda')
            def actions(history,last,hand,depth,seat=1):
                if depth==1 and seat==1:return choices[last,hand]
                return original(history,last,hand,depth,seat)
            policy.engine._response_actions=actions
        rng=np.random.default_rng(seed);samples=[]
        try:
            for at in range(0,games,batch):
                count=min(batch,games-at);deals=pairs[rng.choice(len(pairs),count,p=w)]
                samples.append(play(policy,0,deals,rng.random((count,70),dtype=np.float32),other,br))
                write_json(out/'progress.json',dict(status='evaluating',opponent=name,completed=at+count,total=games,seconds=time.time()-t))
        finally:policy.engine._response_actions=original
        x=np.concatenate(samples).astype(np.float64);mean=float(x.mean());ci=float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
        saved[name]=dict(p1_win=mean,p1_win_ci95=[mean-ci,mean+ci],games=len(x),seconds=time.time()-t,
                         seed=seed,batch=batch,snapshot=str(snapshot))
        np.save(out/(name+'_samples.npy'),x.astype(np.float32));write_json(out/'metrics.json',saved)
        print(json.dumps({name:saved[name]}),flush=True)
        policy.engine.responder=None;policy.engine.later_choices.clear()
        if br:br._probs.rows.clear();br._reach.cache_clear()
        del br,other
    write_json(out/'progress.json',dict(status='complete',completed=games,total=games))
    return saved

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ('root','snapshot','out'):ap.add_argument('--'+n,type=Path,required=True)
    ap.add_argument('--games',type=int,default=65536);ap.add_argument('--batch',type=int,default=4096)
    ap.add_argument('--only');ap.add_argument('--early',type=Path);ap.add_argument('--seed',type=int,default=20268127)
    a=ap.parse_args();torch.set_num_threads(1);evaluate(**vars(a))
