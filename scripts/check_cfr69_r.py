"""69-claim R policy, range, responder and independent replay checks on the VM."""
from itertools import combinations
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_r_policy import RPolicy,make_responder
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout,deal_distribution
from scripts.run_cfr69_nested_table_first import fallback_policy_rows
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.evaluate_cfr69_r import play
from scripts.optimize_cfr69_r_early import backward
from scripts.cfr69_four_storage import save_json


def main():
    torch.set_num_threads(1)
    root=Path('artifacts/cfr69_r_checks_20261024');root.mkdir(parents=True,exist_ok=True)
    blueprint='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
    out=root/'b_equivalent';out.mkdir(exist_ok=True)
    engine=BatchedOpeningRollout(blueprint,'cuda');k,n=69,126
    triples=np.asarray(list(combinations(range(k),3)),np.int64)
    widths=k-triples[:,-1];offsets=np.r_[0,np.cumsum(widths*n)]
    if not (out/'complete.json').exists() or not json.loads((out/'complete.json').read_text()).get('test_v2'):
        first=fallback_policy_rows(engine,1,np.arange(k)[:,None]).cpu().numpy()
        np.save(out/'p2_first.npy',first)
        second=np.lib.format.open_memmap(out/'p2_second_packed.npy',mode='w+',dtype=np.float32,shape=(int(offsets[-1]),))
        for lo in range(0,len(triples),512):
            t=triples[lo:lo+512];rows=fallback_policy_rows(engine,1,t,batch_size=512).cpu().numpy()
            legal=np.arange(k+1)[None]>t[:,-1,None]+1;legal[:,0]=True
            second[offsets[lo]:offsets[lo+len(t)]]=rows[np.broadcast_to(legal[:,None,:],rows.shape)]
        second.flush()
        save_json(out/'complete.json',dict(format='p2-first-and-packed-second-v1',suffix='B',test_only=True,test_v2=True))
    p=RPolicy(blueprint,out,group_kernel='native');br=make_responder(p)
    rng=np.random.default_rng(8877)
    chosen=triples[rng.choice(len(triples),64,replace=False)]
    hids=[sum(1<<int(c) for c in t) for t in chosen]
    hist=torch.zeros((64,k),device='cuda');hist.scatter_(1,torch.as_tensor(chosen,device='cuda'),1)
    hands=np.arange(64)%n
    gpu=p.probs(hist,torch.as_tensor(chosen[:,-1],device='cuda'),torch.as_tensor(hands,device='cuda'),3).cpu().numpy()
    cpu=np.stack([p.second_row(h)[hand] for h,hand in zip(hids,hands)])
    np.testing.assert_array_equal(gpu,cpu)
    ref=fallback_policy_rows(engine,1,chosen,batch_size=64).cpu().numpy()
    np.testing.assert_allclose(gpu,ref[np.arange(64),hands],atol=3e-6)
    # Nontrivial second action rows, distinct from B, must affect fetch AND reach.
    for t in chosen:
        hid=sum(1<<int(c) for c in t)
        row=p.second_row(hid);last=int(t[-1])
        if last<68:
            changed=row.copy();changed[:]=0;changed[:,0]=np.linspace(.1,.9,n);changed[:,last+2]=1-changed[:,0]
            original=p.second_row
            p.second_row=lambda h,original=original,hid=hid,changed=changed:changed if h==hid else original(h)
    br=make_responder(p);slow=CustomBatchedBR(p,depth=1,cache_size=32000)
    np.testing.assert_array_equal(br.depth_one_choices_many([0]*n,np.arange(n),0),
                                  slow.depth_one_choices_many([0]*n,np.arange(n),0))
    testroots=[]
    for t in chosen:
        if t[-1]<68:testroots.append(tuple(map(int,t))+(int(t[-1])+1,))
    hh=np.arange(n)
    maxreach=0;agreement=0;ties=0;max_gap=0.
    for t in testroots[:12]:
        c,r,a,b=t;hid=sum(1<<x for x in t)
        br._fetch([1<<c,sum(1<<x for x in t[:3])])
        expected=np.asarray(p.first[c,:,r+1],np.float64)*p.second_row(sum(1<<x for x in t[:3]))[:,b+1]
        actual=br._reach(hid,0);maxreach=max(maxreach,float(np.max(abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,atol=1e-12)
        fast=br.depth_one_choices_many([hid]*n,hh,0,history_batch_size=32)
        reference=slow.depth_one_choices_many([hid]*n,hh,0,history_batch_size=32)
        different=fast!=reference
        if different.any():
            actions,values=br._matmul_values(hid,hh[different],0,np.float64)
            mass=br.blockers[hh[different]]@br._reach(hid,0)
            indices=np.asarray([actions.index(int(a)) for a in fast[different]])
            gap=(values.max(1)-values[np.arange(len(indices)),indices])/np.maximum(mass,1e-300)
            max_gap=max(max_gap,float(gap.max(initial=0)))
            assert (gap<3e-7).all(),(t,gap)
            ties+=int(different.sum())
        agreement+=int((~different).sum())
    # B-equivalent whole-game replay against established rollout machinery.
    p=RPolicy(blueprint,out,group_kernel='native');pairs,weights=deal_distribution(p.spec,p.engine.hands)
    deals=pairs[rng.choice(len(pairs),2048,p=weights)];h0,h1=deals.T;draw=rng.random((len(deals),70),dtype=np.float32)
    opening=fallback_policy_rows(engine,0,np.empty((1,0),np.uint8))[0,:,1:].cpu().numpy()
    c=(opening[h0].cumsum(1)<=draw[:,0,None]).sum(1).clip(0,68).astype(np.uint8)
    expected=engine.run(h0.astype(np.uint8),h1.astype(np.uint8),c,draw[:,1:])
    actual=play(p,'B',h0,h1,draw)
    np.testing.assert_allclose(actual,expected,atol=2e-5)
    # Exact backward selection vs independent enumeration of every early P1 pure plan.
    # Small structural oracle only; all actual policy tests above use 69 claims.
    kk,nn=5,3;tt=np.asarray(list(combinations(range(kk),3)))
    truth=rng.integers(0,2,(kk,nn,nn)).astype(bool)
    first=rng.random((kk,nn,kk+1))
    second={}
    for c0 in range(kk):first[c0,:,1:c0+2]=0
    first/=first.sum(2,keepdims=True)
    cond=rng.random((nn,nn));cond/=cond.sum(1,keepdims=True)
    leaves={t:rng.uniform(-1,1,(nn,nn)) for t in combinations(range(kk),4)}
    totals=[]
    for c0,r,a in tt:
        actions=[-1]+list(range(a+1,kk));sp=rng.random((nn,len(actions)));sp/=sp.sum(1,keepdims=True)
        second[c0,r,a]=(actions,sp)
        mat=sp[:,0][None]*np.where(truth[a],1.,-1.)
        for j,b in enumerate(actions[1:],1):mat+=sp[:,j][None]*leaves[c0,r,a,b]
        totals.append((cond*first[c0,:,r+1][None]*mat).sum(1))
    dummy=SimpleNamespace(k=kk,n=nn,triples=tt,first=first,engine=SimpleNamespace(truth=torch.as_tensor(truth)))
    op,response,vals=backward(dummy,cond,np.asarray(totals))
    for h in range(nn):
        for c0 in range(kk):
            value=sum(cond[h,y]*first[c0,y,0]*(1 if truth[c0,h,y] else -1) for y in range(nn))
            for r in range(c0+1,kk):
                candidates=[]
                for a in [-1]+list(range(r+1,kk)):
                    v=0.
                    for y in range(nn):
                        if a==-1:child=-1 if truth[r,h,y] else 1
                        else:
                            actions,sp=second[c0,r,a]
                            child=sp[y,0]*(1 if truth[a,h,y] else -1)
                            child+=sum(sp[y,j]*leaves[c0,r,a,b][h,y] for j,b in enumerate(actions[1:],1))
                        v+=cond[h,y]*first[c0,y,r+1]*child
                    candidates.append(v)
                value+=max(candidates)
            np.testing.assert_allclose(vals[h,c0],value,atol=1e-12)
    result=dict(policy_rows_equal=True,range_max_error=maxreach,responder_agreement_hands=agreement,
                numerical_ties=ties,max_tie_score_gap=max_gap,
                replay_max_error=float(np.max(abs(actual-expected))),early_backward_oracle=True)
    save_json(root/'checks.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
