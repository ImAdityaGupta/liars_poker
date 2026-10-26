"""Both seats of the composite policy, against fixed B/J and its own fresh D1."""
import argparse,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from liars_poker.training.average_policy_refit import atomic_json


@torch.inference_mode()
def play(policy,seat,pairs,draws,other=None,br=None,*,attacker_prefix=False,audit=None):
    if attacker_prefix and policy.prefix_mode!='both':
        raise ValueError('A frozen attacker prefix requires the two-seat prefix diagnostic')
    e=policy.engine;n=len(pairs)
    hands=torch.as_tensor(pairs.astype(np.int64),device='cuda')
    hist=torch.zeros((n,69),device='cuda');last=torch.full((n,),-1,device='cuda',dtype=torch.long)
    ids=torch.arange(n,device='cuda');mass=torch.ones(n,device='cuda');score=torch.zeros(n,device='cuda')
    draws=torch.as_tensor(draws,device='cuda')
    if audit is not None:
        early=torch.zeros(n,device='cuda');reach=torch.zeros(n,device='cuda')
        d1_depths=[]
    for depth in range(70):
        if not len(ids):break
        if audit is not None and depth==4:reach[ids]=mass
        actor=depth%2;choices=None
        if actor==seat: p=policy.probs(hist,last,hands[:,actor],depth)
        elif br is not None and attacker_prefix and depth<4:
            p=policy.prefix.probs_ids(hist,hands[:,actor],depth)
        elif br is not None:
            if audit is not None:d1_depths.append(depth)
            if depth==0:
                if not hasattr(br,'opening_choices'):
                    br.opening_choices=torch.as_tensor(br.depth_one_choices_many([0]*126,np.arange(126),0,history_batch_size=32).astype(np.int64),device='cuda')
                choices=br.opening_choices[hands[:,actor]]
            else: choices=e._response_actions(hist,last,hands[:,actor],depth,seat=actor)
        elif hasattr(other,'prefix'):
            p=other.probs(hist,last,hands[:,actor],depth)
        else:
            logits=other.model[actor](torch.cat((e.hand_features[hands[:,actor]],hist),1))
            logits[:,1:].masked_fill_(e.claim_indices[None]<=last[:,None],-torch.inf)
            if depth==0:logits[:,0]=-torch.inf
            p=torch.softmax(logits,1)
        call=(choices==-1).float() if choices is not None else p[:,0]
        if depth:
            truth=e.truth[last,hands[:,0],hands[:,1]]
            p1win=truth.float() if actor==1 else (~truth).float()
            contribution=mass*call*(p1win if seat==0 else 1-p1win)
            score[ids]+=contribution
            if audit is not None and depth<4:early[ids]+=contribution
        mass*=1-call
        keep=(mass>1e-12)&(last<68)
        if not bool(keep.any()):break
        if choices is not None:nxt=choices[keep]
        else:
            probs=p[keep,1:];u=draws[ids[keep],depth]*probs.sum(1)
            nxt=(probs.cumsum(1)<=u[:,None]).sum(1).clamp_max(68)
        assert bool((nxt>last[keep]).all())
        ids,hands,mass,hist=ids[keep],hands[keep],mass[keep],hist[keep]
        hist.scatter_(1,nxt[:,None],1);last=nxt
    if audit is not None:
        audit.update(early=early.cpu().numpy(),reach=reach.cpu().numpy(),d1_depths=d1_depths)
    return score.cpu().numpy()


def evaluate(suffix,m,r,b,j,out,games=16384,batch=2048,prefix_mode='both',reference_r=None,reference_m=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    policy=SuffixPolicy(suffix,m,r,prefix_mode=prefix_mode)
    pairs,w=deal_distribution(policy.spec,policy.engine.hands)
    results={}
    for seat in (0,1):
        for name,path in [('B',b),('J',j),('prefix_B',b),('fresh_D1',None)]:
            t=time.time();br=responder(policy) if path is None else None
            other=(SuffixPolicy(path,reference_m or m,reference_r or r,prefix_mode=prefix_mode) if name=='prefix_B' else BatchedOpeningRollout(str(path),'cuda')) if path else None
            rng=np.random.default_rng(202610258);values=[]
            for at in range(0,games,batch):
                count=min(batch,games-at);sample=pairs[rng.choice(len(pairs),count,p=w)]
                values.append(play(policy,seat,sample,rng.random((count,70),dtype=np.float32),other,br))
                atomic_json(out/'progress.json',dict(status='evaluating',seat=seat+1,opponent=name,games=at+count,total=games,seconds=time.time()-t))
            x=np.concatenate(values).astype(np.float64);mean=x.mean();half=1.96*x.std(ddof=1)/np.sqrt(len(x))
            key=f'P{seat+1}_{name}'
            results[key]=dict(win=float(mean),ci95=[float(mean-half),float(mean+half)],games=len(x),seconds=time.time()-t)
            np.save(out/(key+'_samples.npy'),x.astype(np.float32))
            baseline=out.parent/'baseline'/(key+'_samples.npy')
            if out.name!='baseline' and baseline.exists():
                bx=np.load(baseline)
                # Matching sample count, seed and batch schedule are required.
                metadata=out.parent/'baseline'/'sampling.json'
                match=json.loads(metadata.read_text()) if metadata.exists() else {}
                if len(bx)==len(x) and match==dict(seed=202610258,games=games,batch=batch,prefix_mode=prefix_mode):
                    delta=x-bx;dh=1.96*delta.std(ddof=1)/np.sqrt(len(delta))
                    results[key].update(delta_vs_baseline=float(delta.mean()),
                        delta_ci95=[float(delta.mean()-dh),float(delta.mean()+dh)])
            atomic_json(out/'metrics.json',results)
            print(json.dumps({f'P{seat+1}_{name}':results[f'P{seat+1}_{name}']}),flush=True)
            if br:
                br._probs.rows.clear();br._reach.cache_clear();policy.engine.later_choices.clear()
                policy.engine.responder=None
    atomic_json(out/'sampling.json',dict(seed=202610258,games=games,batch=batch,prefix_mode=prefix_mode))
    atomic_json(out/'progress.json',dict(status='complete'))
    return results


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for name in ('suffix','m','b','j','out'):ap.add_argument('--'+name,required=True)
    ap.add_argument('--r');ap.add_argument('--prefix-mode',choices=['both','p1'],default='both')
    ap.add_argument('--games',type=int,default=16384);ap.add_argument('--batch',type=int,default=2048)
    a=ap.parse_args();torch.set_num_threads(1)
    evaluate(**vars(a))
