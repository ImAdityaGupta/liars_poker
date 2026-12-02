"""Final G50 candidate: actual-policy attackers and frozen-policy matches."""
import argparse
import time
import numpy as np
import torch
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,event
from scripts.pbs_final_study import FINAL,identity,recipe
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_final_engine import FinalSearch
from scripts.pbs_regularized_gadget import RegularizedPolicy
from scripts.pbs_match_policies import lazy_plan,Policies

def players(arm=None,count=512,folder=None,ident=None):
    ident=ident or identity();arm=arm or ident['arm'];folder=folder or FINAL/'opening'
    assert read(folder/'complete.json')['identity']==ident
    d,t,c,net,_=load(arm,count);plan=lazy_plan(folder,lambda **v:event(**v))
    cfg=recipe()['later']
    search=FinalSearch(d,t,net,alpha=.5,updates=cfg['updates'],extra_edges=cfg['extra_edges'],
        passes=cfg['stages'],selection_updates=cfg['selection_updates'],max_depth=cfg['max_depth'],terminal_cutoff=cfg['terminal_cutoff'],
        progress=lambda v:event(stage='final_later_search',**v))
    return d,t,net,[RegularizedPolicy(search,s,plan.block(s),max_blocks=32) for s in (0,1)]

@torch.no_grad()
def attackers(games):
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs_sog_evaluation import play
    from scripts.run_pbs_minraise_d1 import records,summarize
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    ident=identity();d,t,net,policies=players()
    manifest=dict(identity=ident,seed=2026112700,controls='H152 rollouts256 coefficient1',prefixes=[0,1,2],attacker='StableActualD1')
    prior=read(FINAL/'evaluation.json')
    if prior:assert prior==manifest
    else:atomic(FINAL/'evaluation.json',manifest)
    d1=[StableActualD1(p) for p in policies]
    attacks={n:[MinRaiseD1(p,n,base=b) for p,b in zip(policies,d1)] for n in (0,1,2)}
    class Controls(HybridRolloutControls):
        prefix=0;attacker_seat=-1
        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            if actor==self.attacker_seat and all(int(h).bit_count()//2<self.prefix for h in histories):
                assert bool(((probabilities>0).sum(-1)==1).all())
                return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
            return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)
    control=Controls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),t,counts=(256,),seed=2026112700,inference_rows=16384)
    panels={n:[records(FINAL/f'n{n}',s) for s in (0,1)] for n in (0,1,2)}
    for i in range(games):
        for n in (0,1,2):
            for s in (0,1):
                if i<len(panels[n][s]):continue
                seed=2026112700+s*1000003+i*1009;control.generator.manual_seed(seed+70000000)
                control.prefix=n;control.attacker_seat=1-s;ps=[attacks[n][s],attacks[n][s]];ps[s]=policies[s]
                event(stage='final_attack_scoring',prefix=n,seat=s,completed=i,requested=games)
                start=time.perf_counter();before=policies[s].solves
                row=play(d,t,ps,np.random.default_rng(seed),control=control,tracked=s)
                assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-start,new_solves=policies[s].solves-before,
                    **path_details(row['actions'],s,policies[s].opening,n))
                atomic(FINAL/f'n{n}/records/p{s+1}_{i:07d}.json',row);panels[n][s].append(row)
                result=summarize(panels[n],games);result.update(arm='final_'+ident['arm'],train_per_claim=512,prefix=n)
                atomic(FINAL/f'n{n}/result.json',result)
                event(stage='final_attack_result',prefix=n,seat=s,completed=i+1,requested=games,scores=result['scores'],gap=result['gap'])

@torch.no_grad()
def matches(games):
    from scripts.pbs_frozen_matches import evaluate
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.run_pbs_frozen_matrix import stat
    ident=identity();d,t,net,ps=players();policies=Policies(lambda **v:event(**v));policies.players['FINAL']=ps
    control=HybridRolloutControls(policies.hybrid,t,counts=(256,1024),seed=2026112700,inference_rows=16384)
    panels={name:[{},{}] for name in ('H152','G50')}
    for name in panels:
        for seat in (0,1):
            for p in (FINAL/f'matches/{name}/records').glob(f'p{seat+1}_*.json'):
                r=read(p);panels[name][seat][r['index']]=r
    def publish(name):
        pools=panels[name];n=min(map(len,pools))
        if not n:return
        assert all(all(i in p for i in range(n)) for p in pools)
        scores=[stat([p[i]['controlled'] for i in range(n)]) for p in pools]
        balanced=sum(s['win_percent'] for s in scores)/2;half=sum(s['half_pp']**2 for s in scores)**.5/2 if n>1 else None
        atomic(FINAL/f'matches/{name}/result.json',dict(opponent=name,n=n,scores=scores,balanced=balanced,
            ci95=[balanced-half,balanced+half] if half is not None else None,identity=ident))
    def save(row):
        name=row['right'];s=row['seat'];i=row['index'];dest=FINAL/f'matches/{name}/records/p{s+1}_{i:07d}.json'
        assert not dest.exists();atomic(dest,row);panels[name][s][i]=row;publish(name)
    for start in range(0,games,8):
        tasks=[]
        for num,name in enumerate(panels):
            for s in (0,1):
                for i in range(start,min(start+8,games)):
                    if i in panels[name][s]:continue
                    tasks.append(dict(left='FINAL',right=name,seat=s,index=i,seed=2026112700+num*10000019+s*1000003+i*1009))
        if not tasks:continue
        # Fixed cohort seeds; completed records are never overwritten on resume.
        control.generator.manual_seed(2026112700+start*101)
        evaluate(tasks,policies,d,t,control,save,lambda **v:event(**v))
    event(stage='final_matches_complete',games=games)

def precision():
    from scripts import precision_pbs_continuation_games as p
    old=p.folder_for;p.folder_for=lambda *a,**kw:FINAL
    try:p.run(identity()['arm'],512)
    finally:p.folder_for=old

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['attack','matches','precision']);p.add_argument('--games',type=int,default=64);a=p.parse_args()
    if a.task=='attack':attackers(a.games)
    elif a.task=='matches':matches(a.games)
    else:precision()
