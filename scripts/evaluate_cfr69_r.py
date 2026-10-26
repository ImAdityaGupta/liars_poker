"""Batched whole-game R evaluation; reports P2 wins with deal/rollout CIs."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_r_policy import RPolicy,make_responder
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.cfr69_four_storage import save_json


@torch.inference_mode()
def play(policy,opponent,h0,h1,draws,br=None,m=None,early=None,j=None,attacker_engine=None):
    engine=policy.engine;k,n=policy.k,policy.n
    count=len(h0);device=engine.device
    h0=torch.as_tensor(h0.astype(np.int64),device=device);h1=torch.as_tensor(h1.astype(np.int64),device=device)
    history=torch.zeros((count,k),device=device);last=torch.full((count,),-1,device=device,dtype=torch.long)
    ids=torch.arange(count,device=device);draws=torch.as_tensor(draws,device=device)
    mass=torch.ones(count,device=device);result=torch.zeros(count,device=device)
    for depth in range(k+1):
        if not len(ids):break
        hand=h1 if depth%2 else h0
        choices=None
        if depth%2:
            probs=policy.probs(history,last,hand,depth)
        elif early is not None and depth==0:
            choices=early['opening'][hand]
        elif early is not None and depth==2:
            claims=torch.nonzero(history,as_tuple=True)[1].reshape(-1,2)
            choices=early['response'][claims[:,0],claims[:,1],hand]
        elif early is not None and 'call_menu' in early and depth==4:
            claims=torch.nonzero(history,as_tuple=True)[1].reshape(-1,4)
            triple=policy.lookup3[claims[:,0],claims[:,1],claims[:,2]]
            public=early['quad_base'][triple]+claims[:,3]-claims[:,2]-1
            call_option=((early['call_menu'][public,hand//8].long()>>(hand%8))&1).bool()
            logits=engine.model[0](torch.cat((engine.hand_features[hand],history),1))
            logits[:,1:].masked_fill_(engine.claim_indices[None]<=last[:,None],-torch.inf)
            probs=torch.softmax(logits,1)
            probs[call_option]=0;probs[call_option,0]=1
        elif br is not None:
            # Cross-play can freeze a responder built against another P2 policy.
            # The default remains the defender's own fresh responder.
            choices=(attacker_engine or engine)._response_actions(history,last,hand,depth-1,seat=0)
        elif m is not None and depth==0:
            probs=torch.cat((torch.zeros((len(ids),1),device=device),m['opening'][hand]),1)
        elif m is not None and depth==2:
            claims=torch.nonzero(history,as_tuple=True)[1].reshape(-1,2)
            probs=m['response'][m['index'][claims[:,0],claims[:,1]],hand]
        else:
            model=(j or engine)
            logits=model.model[0](torch.cat((model.hand_features[hand],history),1))
            logits[:,1:].masked_fill_(model.claim_indices[None]<=last[:,None],-torch.inf)
            if depth==0:logits[:,0]=-torch.inf
            probs=torch.softmax(logits,1)
        call=(choices==-1).float() if choices is not None else probs[:,0]
        if depth:
            sign=torch.where(engine.truth[last,h0,h1],1.,-1.)
            result[ids]+=mass*call*(sign if depth%2 else -sign)
        mass*=1-call
        keep=(mass>=1e-12)&(last<k-1)
        if not bool(keep.any()):break
        if choices is not None:nxt=choices[keep]
        else:
            p=probs[keep,1:];threshold=draws[ids[keep],depth]*p.sum(1)
            nxt=(p.cumsum(1)<=threshold[:,None]).sum(1).clamp_max(k-1)
        if bool((nxt<=last[keep]).any()):raise AssertionError('Illegal evaluation action')
        ids,h0,h1,mass=ids[keep],h0[keep],h1[keep],mass[keep]
        history=history[keep];history.scatter_(1,nxt[:,None],1);last=nxt
    return result.cpu().numpy()


def summarize(payoffs):
    x=(1-np.asarray(payoffs,dtype=np.float64))/2
    mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
    return dict(p2_win=mean,p2_win_ci95=[max(0.,mean-1.96*se),min(1.,mean+1.96*se)],games=len(x))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--blueprint',required=True);ap.add_argument('--snapshot',required=True)
    ap.add_argument('--b-policy',help='Actual B control, separate from the defender continuation network')
    ap.add_argument('--j-policy',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--m02',required=True);ap.add_argument('--latest-m',required=True)
    ap.add_argument('--games',type=int,default=16384);ap.add_argument('--batch',type=int,default=2048)
    ap.add_argument('--seed',type=int,default=20263100);ap.add_argument('--early')
    ap.add_argument('--only',default='B,J,M02,M10,D1')
    ap.add_argument('--early-continuation',choices=('d1','b-call'),default='d1')
    args=ap.parse_args();torch.set_num_threads(1)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    policy=RPolicy(args.blueprint,args.snapshot,group_kernel='native')
    pairs,weights=deal_distribution(policy.spec,policy.engine.hands)
    results=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else {}
    options=[('optimized_early_D1' if args.early_continuation=='d1' else 'optimized_early_B_CALL')] if args.early else args.only.split(',')
    br=None
    for opponent in options:
        if opponent in results and results[opponent]['games']>=args.games:continue
        start=time.time();early=m=j=None
        if opponent in ('D1','optimized_early_D1'):br=make_responder(policy)
        else:br=None
        if args.early:
            saved=np.load(args.early)
            early={key:torch.as_tensor(saved[key].astype(np.int64),device='cuda') for key in ('opening','response')}
            if args.early_continuation=='b-call':
                early['call_menu']=torch.as_tensor(np.load(Path(args.early).parent/'call_menu.npy'),device='cuda')
                early['quad_base']=torch.as_tensor(np.r_[0,np.cumsum(policy.widths-1)][:-1],device='cuda')
        if opponent.startswith('M'):
            path=Path(args.m02 if opponent=='M02' else args.latest_m)
            index=torch.full((69,69),-1,device='cuda',dtype=torch.long)
            pub=np.asarray(list(combinations(range(69),2)))
            index[tuple(torch.as_tensor(pub.T,device='cuda'))]=torch.arange(len(pub),device='cuda')
            m={key:torch.as_tensor(np.load(path/f'{key}.npy'),device='cuda') for key in ('opening','response')}
            m['index']=index
        if opponent=='J':j=BatchedOpeningRollout(args.j_policy,'cuda',opponent=args.blueprint)
        elif args.b_policy and opponent in ('B','M02','M10'):
            j=BatchedOpeningRollout(args.b_policy,'cuda',opponent=args.blueprint)
        rng=np.random.default_rng(args.seed);returns=[]
        for at in range(0,args.games,args.batch):
            count=min(args.batch,args.games-at);sample=pairs[rng.choice(len(pairs),count,p=weights)]
            draws=rng.random((count,70),dtype=np.float32)
            returns.append(play(policy,opponent,sample[:,0],sample[:,1],draws,br,m,early,j))
            partial=summarize(np.concatenate(returns))
            save_json(out/'progress.json',dict(status='running',opponent=opponent,total=args.games,
                       seconds=time.time()-start,**partial))
        results[opponent]=summarize(np.concatenate(returns))|dict(seconds=time.time()-start,seed=args.seed,
                          snapshot=args.snapshot,early_policy=args.early)
        save_json(out/'metrics.json',results);print(json.dumps({opponent:results[opponent]}),flush=True)
        if br:
            br._probs.rows.clear();br._reach.cache_clear();policy.engine.later_choices.clear()
    save_json(out/'progress.json',dict(status='complete'))


if __name__=='__main__':main()
