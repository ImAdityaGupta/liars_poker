"""A tiny range-responsive game made from real frozen teacher strategies.

Two teacher profiles from one history provide two strategies per player.
Cross-payoff matrices are reconstructed exactly. Values at a different
history/range with the same latest claim are held out from bank construction.
This is a local restricted-game test, not a whole-game strength result.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_teacher_payoff_matrix import extract
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_sog import Solution
from scripts.control_pbs_leaf_study import identity,same


def solve_bank(matrix,exact,d,x,y,steps=1024):
    """Actor CALL/two modes versus opponent two modes, using fixed payoffs."""
    matrix=matrix*d;exact=exact*d
    mx=(y@d.T).clamp_min(1e-30);my=(x@d).clamp_min(1e-30)
    call=x.new_empty(x.shape);call.copy_(y@exact.T/mx)
    r=x.new_zeros(*x.shape,3);s=x.new_zeros(*x.shape,2)
    pa=torch.full_like(r,1/3);pb=torch.full_like(s,.5);aa=torch.zeros_like(pa);bb=torch.zeros_like(pb)
    def policy(z):
        mass=z.sum(-1,keepdim=True)
        return torch.where(mass>1e-30,z/mass.clamp_min(1e-30),1/z.shape[-1])
    for step in range(1,steps+1):
        q=torch.stack((call,*[sum((y*pb[:,:,k])@matrix[a,k].T for k in (0,1))/mx for a in (0,1)]),-1)
        r=(r+q-(q*pa).sum(-1,keepdim=True)).clamp_min(0);pa=policy(r)
        oq=-torch.stack([sum((x*pa[:,:,a+1])@matrix[a,k] for a in (0,1)) for k in (0,1)],-1)/my[:,:,None]
        s=(s+oq-(oq*pb).sum(-1,keepdim=True)).clamp_min(0);pb=policy(s)
        aa+=step*pa;bb+=step*pb
    pa=aa/(steps*(steps+1)/2);pb=bb/(steps*(steps+1)/2)
    q=torch.stack((call,*[sum((y*pb[:,:,k])@matrix[a,k].T for k in (0,1))/mx for a in (0,1)]),-1)
    common=-(x*pa[:,:,0])@exact/my
    oq=-torch.stack([sum((x*pa[:,:,a+1])@matrix[a,k] for a in (0,1)) for k in (0,1)],-1)/my[:,:,None]
    va=(pa*q).sum(-1);vo=common+(pb*oq).sum(-1)
    joint=(x*mx).sum(1);gap=((q.max(-1).values*x*mx).sum(1)+((common+oq.max(-1).values)*y*my).sum(1))/joint
    return pa,pb,va,vo,gap


@torch.no_grad()
def expanded_bank_profile(q,pa,pb,actor,x,y):
    """Realization-weighted mixture of the bank's complete teacher strategies."""
    e=q.e;b=e.batch;h=len(e.d);tree=e.tree
    reach=e.reaches(q.p,torch.ones_like(x),torch.ones_like(y))
    profiles=[]
    for seat in (0,1):
        weights=pa[:,:,1:] if seat==actor else pb
        numerator=torch.zeros_like(q.p[seat])
        for k,j in enumerate((0,3)):
            numerator+=weights[:,:,k][:,None]*reach[seat][j,tree.parents[seat]][None]*q.p[seat][j][None]
        p=e.normalize(numerator,seat)
        if seat==actor:
            edges=torch.arange(int(tree.offsets[0]),int(tree.offsets[0]+tree.degrees[0]),device=e.d.device)
            local=tree.local[edges];p[:,local]=numerator[:,local]
            call=local[tree.column[edges]==0];assert len(call)==1
            p[:,call[0]]+=pa[:,:,0]
        profiles.append(p)
    cp=e.choice_average().view(b,len(tree.boundary),2,h)
    numerator=torch.zeros_like(cp)
    for k,j in enumerate((0,3)):
        numerator+=pa[:,:,k+1][:,None,None]*reach[actor][j,tree.boundary][None,:,None]*cp[j][None]
    den=numerator.sum(2,keepdim=True);choice=torch.where(den>1e-30,numerator/den.clamp_min(1e-30),.5)
    return profiles,choice.reshape_as(e.choice_sum)


@torch.no_grad()
def attack_bank(q,profiles,choice,x,y,predicted):
    e=q.e;previous=e.choice_average;e.choice_average=lambda:choice
    try:
        reach=e.reaches(profiles,x,y);values=[];br=[]
        for seat in (0,1):
            leaf=e.leaves(reach,seat)
            values.append(e.backup(profiles,reach,seat,leaf)[0][:,0])
            brleaf=e.leaves(reach,seat,best_response=True) if seat==e.tree.actor else leaf
            br.append(e.backup(profiles,reach,seat,brleaf,best_response=True)[0][:,0])
        mass=(y@e.d.T,x@e.d);joint=(x*mass[0]).sum(1)
        actual=torch.cat([values[s]/mass[s].clamp_min(1e-30) for s in (0,1)],1)
        torch.testing.assert_close(actual,predicted,atol=5e-5,rtol=5e-4)
        gap=sum((br[s]*(x,y)[s]).sum(1) for s in (0,1))/joint
        return gap,dict(realization_value_max_error=float((actual-predicted).abs().max()))
    finally:e.choice_average=previous


@torch.no_grad()
def run():
    d,t,c,net=setup();rows=torch.load(OUT/'broader_data/rows.pt',map_location='cpu',weights_only=False)
    groups={}
    def held(history):return int(hashlib.sha256(str(history).encode()).hexdigest()[:8],16)%5==0
    for r in rows:
        if 12<=r['last']<=48:groups.setdefault((r['actor'],r['last']),{}).setdefault(r['history'],[]).append(r)
    candidates=[]
    for key,histories in sorted(groups.items(),key=lambda v:v[0][1]):
        train=[v for k,v in histories.items() if not held(k) and len(v)==4]
        test=[v for k,v in histories.items() if held(k) and len(v)==4]
        if train and test:candidates.append((key,sorted(train[0],key=lambda r:r['variant'])+sorted(test[0],key=lambda r:r['variant'])))
    chosen=[candidates[i] for i in sorted(set(np.linspace(0,len(candidates)-1,min(4,len(candidates))).astype(int)))]
    folder=OUT/'strategy_bank_attack';folder.mkdir(exist_ok=True);results=[]
    for (actor,last),selected in chosen:
        x=torch.stack([r['x'] for r in selected]).to(d);y=torch.stack([r['y'] for r in selected]).to(d);h=len(d)
        start=time.perf_counter()
        # Choose the public tree from the TRAINING history only. Then solve
        # all ranges independently on that fixed tree: held-out ranges never
        # influence expansion selection or the bank's training strategies.
        chosen_tree=LargeChoiceSearch(d,t,net,updates=128,extra_edges=16384,passes=2,selection_updates=16).solve(selected[0]['history'],x[:4],y[:4])
        tree=chosen_tree.e.tree;del chosen_tree;clean()
        engine=LargeChoiceEngine(tree,d,t,8,net=net,graph=True);engine.compile(x,y);engine.advance(1024);engine.close()
        q=Solution(engine,selected[0]['history'],None)
        torch.cuda.synchronize();teacher_seconds=time.perf_counter()-start;start=time.perf_counter()
        # Eight cross profiles: the four combinations repeated to keep the
        # engine's fixed batch dimension. No additional teacher solves.
        i0=torch.tensor([0,0,3,3]*2,device=d.device);i1=torch.tensor([0,3,0,3]*2,device=d.device)
        cross=[q.p[0][i0],q.p[1][i1]]
        cp=q.e.choice_average().view(8,len(q.e.tree.boundary),2,h)
        cc=cp[i0 if actor==0 else i1].reshape_as(q.e.choice_sum)
        payoff,checks=extract(q,net,profile=cross,choice=cc)
        bank=payoff[:4].reshape(2,2,h,h)
        if actor==1:bank=-bank.permute(1,0,3,2)
        torch.cuda.synchronize();extraction_seconds=time.perf_counter()-start;start=time.perf_counter()
        own,other=(x,y) if actor==0 else (y,x)
        pa,pb,va,vo,gap=solve_bank(bank,net.call_utility[last],d,own,other)
        torch.cuda.synchronize();bank_seconds=time.perf_counter()-start
        predicted=torch.cat((va,vo),1) if actor==0 else torch.cat((vo,va),1)
        profiles,choice=expanded_bank_profile(q,pa,pb,actor,x,y)
        full_gap,mix_check=attack_bank(q,profiles,choice,x,y,predicted)
        mass=(y@d.T,x@d);target=torch.cat([q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)],1)
        post=torch.cat((x*mass[0],y*mass[1]),1);post/=post.sum(1,keepdim=True)
        original=net.predict(torch.full((8,),last,device=d.device),x,y,torch.full((8,),actor,device=d.device))
        def rmse(pred,ids):return float(((pred[ids]-target[ids]).square()*post[ids]).sum(1).mean().sqrt())
        joint=(x*mass[0]).sum(1)
        teacher_gap=sum((q.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
        record=dict(actor=actor,last=last,teacher_seconds=teacher_seconds,extraction_seconds=extraction_seconds,bank_seconds=bank_seconds,
            teacher_gap_max=float(teacher_gap.max()),training_history=str(selected[0]['history']),heldout_history=str(selected[4]['history']),
            bank_gap_max=float(gap.max()),seen_history_bank_rmse=rmse(predicted,slice(0,4)),
            heldout_history_bank_rmse=rmse(predicted,slice(4,8)),heldout_history_original_rmse=rmse(original,slice(4,8)),
            bank_zero_sum_max=float((predicted*post).sum(1).abs().max()),
            full_tree_gap=full_gap.cpu().tolist(),bank_scalar_value_error=((predicted-target)[:,:h]*post[:,:h]*2).sum(1).abs().cpu().tolist(),
            **mix_check,**checks)
        assert record['bank_zero_sum_max']<5e-6
        torch.save(dict(matrix=bank.cpu(),rows=selected,record=record),folder/f'a{actor}_c{last}.pt')
        results.append(record);atomic(OUT/'strategy_bank_attack.json',dict(results=results,
            interpretation='Realization-weighted bank mixture attacked in the entire larger teacher tree. Gap uses original approximate M at its distant frontier, not the full game.'))
        event(stage='strategy_bank_probe',**record)
        del q,engine,tree,payoff,bank,cross,cp,cc,profiles,choice,x,y;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite structure/data studies complete; real teacher strategy-bank results ready for review.'))
    event(stage='strategy_bank_probe_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        assert read(OUT/'queue.json').get('stage')=='complete'
        old=read(OUT/'strategy_bank_launch.json');assert not(old and same(old))
        with (OUT/'strategy_bank.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_strategy_bank'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'strategy_bank_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            atomic(OUT/'queue.json',dict(stage='strategy_bank_probe',note='Four small cross-history tests of real teacher strategy banks, using exact cross-payoff matrices.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
