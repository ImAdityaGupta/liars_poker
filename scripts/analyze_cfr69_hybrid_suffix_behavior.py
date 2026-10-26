"""Compare B and a frozen neural suffix at identical reached states, both seats."""
import argparse
import json
import math
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.env import Rules
from scripts.cfr69_neural_suffix_policy import SuffixPolicy
from scripts.build_cfr69_p2_p1_d1_column import StableGroupOpeningRollout
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution

FIELDS=['call','entropy_bits','normalized_entropy','raise_mass','raise_jump_sum',
        'raise_entropy_sum','raise_truth_sum','max_probability']


def ratio(num,den):
    num=np.asarray(num,dtype=np.float64);den=np.asarray(den,dtype=np.float64)
    if den.sum()==0:return dict(mean=None,ci95=[None,None])
    mean=num.sum()/den.sum()
    half=1.96*(num-mean*den).std(ddof=1)/np.sqrt(len(num))/den.mean()
    return dict(mean=float(mean),ci95=[float(mean-half),float(mean+half)])


def summarize(x):
    out=dict(expected_visits_per_game=float(x[:,0].mean()),
        games_with_visit=int(np.count_nonzero(x[:,0])),policies={})
    for k,name in enumerate(('B','hybrid')):
        start=1+8*k
        out['policies'][name]={field:ratio(x[:,start+i],x[:,0]) for i,field in enumerate(FIELDS)
                               if field not in ('raise_mass','raise_jump_sum','raise_entropy_sum','raise_truth_sum')}
        for name2,i in [('raise_jump',4),('raise_entropy_bits',5),('raise_truth',6)]:
            out['policies'][name][name2]=ratio(x[:,start+i],x[:,start+3])
    out['action_tv']=ratio(x[:,17],x[:,0]);out['family_tv']=ratio(x[:,18],x[:,0])
    out['paired_change']={field:ratio(x[:,9+i]-x[:,1+i],x[:,0]) for i,field in enumerate(FIELDS)
                          if field in ('call','entropy_bits','normalized_entropy','max_probability')}
    return out


@torch.inference_mode()
def neural(e,hist,last,hand,actor):
    logits=e.model[actor](torch.cat((e.hand_features[hand],hist),1))
    logits[:,1:].masked_fill_(e.claim_indices[None]<=last[:,None],-torch.inf)
    logits[:,0].masked_fill_(last<0,-torch.inf)
    return torch.softmax(logits,1)


@torch.inference_mode()
def panel(hybrid,b,pairs,weights,reference,games,batch,groups,claims):
    rng=np.random.default_rng(2026102617)
    e=hybrid.engine
    allstats=[];rootparts=[[],[]]
    group_matrix=torch.zeros((70,7),device='cuda');group_matrix[0,0]=1
    for f,idx in enumerate(groups):group_matrix[torch.tensor(idx,device='cuda')+1,f+1]=1
    family_by_last=group_matrix[1:].argmax(1)-1
    family_stats=torch.zeros((2,6,19),device='cuda')
    choose=torch.tensor([[math.comb(c,i+1) for i in range(5)] for c in range(69)],device='cuda')
    for at in range(0,games,batch):
        n=min(batch,games-at)
        hs=pairs[rng.choice(len(pairs),n,p=weights)]
        hands=torch.as_tensor(hs.astype(np.int64),device='cuda')
        draws=torch.as_tensor(rng.random((n,70),dtype=np.float32),device='cuda')
        hist=torch.zeros((n,69),device='cuda');last=torch.full((n,),-1,device='cuda',dtype=torch.long)
        ids=torch.arange(n,device='cuda');mass=torch.ones(n,device='cuda')
        stats=torch.zeros((n,2,3,19),device='cuda');terminal=torch.zeros(n,device='cuda')
        for depth in range(70):
            if not len(ids):break
            actor=depth%2
            pb=neural(b,hist,last,hands[:,actor],actor)
            ph=hybrid.probs(hist,last,hands[:,actor],depth)
            p=pb if reference=='B_selfplay' else ph
            if depth>=4:
                for q in (pb,ph):
                    assert torch.allclose(q.sum(1),torch.ones(len(ids),device='cuda'),atol=3e-6)
                    assert not bool((q[:,1:]*(e.claim_indices[None]<=last[:,None])).any())
                truth=e.truth[:,hands[:,0],hands[:,1]].T.float()
                cols=[torch.ones_like(mass)]
                normalizer=(69-last).float().log2().clamp_min(1)
                for q in (pb,ph):
                    ent=-(q*q.clamp_min(1e-30).log2()).sum(1)
                    raises=q[:,1:];rm=raises.sum(1);rp=raises/rm[:,None].clamp_min(1e-30)
                    rent=-(rp*rp.clamp_min(1e-30).log2()).sum(1)
                    cols.extend([q[:,0],ent,ent/normalizer,rm,
                        (raises*(e.claim_indices[None]-last[:,None])).sum(1),rent*rm,
                        (raises*truth).sum(1),q.max(1).values])
                cols.extend([(pb-ph).abs().sum(1)/2,((pb-ph)@group_matrix).abs().sum(1)/2])
                feats=torch.stack(cols,1)*mass[:,None]
                stats[ids,actor,0]+=feats
                stats[ids,actor,1 if depth in (4,5) else 2]+=feats
                family_stats[actor].index_add_(0,family_by_last[last],feats)
                if depth in (4,5):
                    cs=hist.nonzero(as_tuple=True)[1].reshape(-1,depth)
                    rid=choose[cs,torch.arange(depth,device='cuda')].sum(1)
                    # One row per sampled context; aggregate public roots after GPU work.
                    payload=torch.cat((mass[:,None],feats[:,17:18],
                        mass[:,None]*pb,mass[:,None]*ph,cs.float()),1)
                    rootparts[actor].append((rid.cpu().numpy(),payload.cpu().numpy()))
            if depth:terminal[ids]+=mass*p[:,0]
            mass=mass*(1-p[:,0]);keep=(mass>1e-12)&(last<68)
            if not bool(keep.any()):break
            raises=p[keep,1:];u=draws[ids[keep],depth]*raises.sum(1)
            nxt=(raises.cumsum(1)<=u[:,None]).sum(1).clamp_max(68)
            assert bool((nxt>last[keep]).all())
            ids,hands,mass,hist=ids[keep],hands[keep],mass[keep],hist[keep]
            hist.scatter_(1,nxt[:,None],1);last=nxt
        assert torch.allclose(terminal,torch.ones(n,device='cuda'),atol=3e-6)
        allstats.append(stats.cpu().numpy())
    x=np.concatenate(allstats).astype(np.float64)
    result={f'P{s+1}':{label:summarize(x[:,s,g]) for g,label in enumerate(('all_later','third','fourth_plus'))} for s in (0,1)}
    result['by_last_family']=family_stats.cpu().numpy().tolist()
    result['top_roots']={}
    for s,parts in enumerate(rootparts):
        if not parts:continue
        rid=np.concatenate([p[0] for p in parts]);data=np.concatenate([p[1] for p in parts])
        order=np.argsort(rid);sr=rid[order];starts=np.r_[0,np.flatnonzero(sr[1:]!=sr[:-1])+1]
        sums=np.add.reduceat(data[order,:142].astype(np.float64),starts,axis=0)
        histories=data[order[starts],142:].astype(int)
        top=[]
        for i in np.argsort(sums[:,1])[-8:][::-1]:
            w=sums[i,0];bp=sums[i,2:72]/w;hp=sums[i,72:142]/w
            changes=hp-bp
            top.append(dict(history=histories[i].tolist(),reach=float(w/games),tv=float(sums[i,1]/w),
                contribution=float(sums[i,1]/games),B=bp.tolist(),hybrid=hp.tolist(),
                largest_action_changes=[dict(action=int(a-1),delta=float(changes[a]))
                                        for a in np.argsort(abs(changes))[-5:][::-1]]))
        result['top_roots'][f'P{s+1}']=top
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--iteration',type=int,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--games',type=int,default=131072);a=ap.parse_args()
    torch.set_num_threads(2);t=time.time()
    snap=a.run/'snapshots'/f'{a.iteration:08d}i'
    hybrid=SuffixPolicy(snap/'average_policy',snap,snap)
    b=StableGroupOpeningRollout('artifacts/cfr69_opening_rollout_bench_20261020/base_policy','cuda')
    pairs,w=deal_distribution(hybrid.spec,hybrid.engine.hands)
    claims=Rules(hybrid.spec).claims
    families=['RankHigh','Pair','TwoPair','Trips','FullHouse','Quads']
    groups=[[i for i,(f,_) in enumerate(claims) if f==kind] for kind in families]
    out=dict(iteration=a.iteration,games=a.games,batch=4096,seed=2026102617,
        families=families,groups=groups,claims=claims,panels={})
    for ref in ('B_selfplay','hybrid_selfplay'):
        out['panels'][ref]=panel(hybrid,b,pairs,w,ref,a.games,4096,groups,claims)
        print(ref,json.dumps({s:out['panels'][ref][s]['all_later'] for s in ('P1','P2')}),flush=True)
    out['seconds']=time.time()-t
    a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(out,indent=2))
    print('DONE',out['seconds'],flush=True)


if __name__=='__main__':main()
