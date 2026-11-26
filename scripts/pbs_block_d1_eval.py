"""Independent hand-integrated scoring of a frozen block-search D1 attacker.

Opening policies stay in host RAM; GPU engines are released before attacker
queries. Actual private search draws never enter attacker construction.
"""
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action,fractional_summary
from scripts.pbs_match_controls import action_correction,summarize_controlled


@torch.no_grad()
def trajectory(search,attacker,seat,opening_policy,opening_belief,seed,controls=None,log=None):
    log=log or (lambda **kw:None);device=search.d.device;h=len(search.d);k=search.t.shape[-1]
    rng=np.random.default_rng(seed);joint=(search.d.double()/search.d.double().sum())[None]
    x=search.d.new_full((1,h),1/h);y=x.clone();history=0;root=-1;node=0
    p,b=opening_policy,opening_belief;cv=np.zeros(len(controls.names) if controls else 0)
    started=time.perf_counter();queries=0;unsupported=[]
    for ply in range(k+1):
        actor=ply%2;last=history.bit_length()-1
        if last==k-1:
            wins=search.t[:,:,-1].double() if actor!=seat else 1-search.t[:,:,-1].double()
            return dict(score=float((joint[0]*wins).sum()),controls=cv.tolist(),plies=ply+1,
                        seconds=time.perf_counter()-started,new_solves=queries,unsupported=unsupported)
        tree=search.tree(root,0);off=int(tree.offsets[node]);degree=int(tree.degrees[node])
        columns=tree.column[off:off+degree][None];edges=torch.arange(off,off+degree)
        if actor==seat:actual=p[edges][None].to(device)
        else:
            choices=torch.as_tensor(attacker.choices([history]),device=device)
            actual=(choices[:,None,:]==columns[:,:,None]).float()
            # Scoring-only audit. Never supplied to the attacker's choices.
            # A disk-cached decision need not have loaded its belief moments.
            attacker.population.query([history])
            support=torch.as_tensor(attacker.population.reaches[history]>0,device=device)
            marginal=joint.sum(2 if seat==0 else 1)[0]
            unsupported.append(float(marginal[~support].sum()))
        assert torch.isfinite(actual).all() and (actual>=0).all() and (actual.sum(1)>0).all()
        actual=actual/actual.sum(1,keepdim=True)
        prob=action_marginal(joint,actual,actor);prob/=prob.sum(1,keepdim=True)
        chosen=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),degree-1)
        chosen_t=torch.tensor([chosen],device=device)
        if controls:
            value=controls.baselines([history],joint,actual,prob,columns,torch.ones_like(columns,dtype=torch.bool),
                                    torch.tensor([last],device=device),actor,torch.tensor([seat],device=device))
            cv+=action_correction(prob,value,chosen_t)[0].cpu().numpy()
        joint=condition_action(joint,actual[:,chosen].double(),actor)
        action=int(columns[0,chosen]);edge=off+chosen
        if action==0:
            wins=search.t[:,:,last].double() if actor!=seat else 1-search.t[:,:,last].double()
            return dict(score=float((joint[0]*wins).sum()),controls=cv.tolist(),plies=ply+1,
                        seconds=time.perf_counter()-started,new_solves=queries,unsupported=unsupported)
        if actor==0:x=valid_range(x*b[edge][None].to(device))
        else:y=valid_range(y*b[edge][None].to(device))
        history|=1<<(action-1);node=int(tree.child[edge])
        # Frontier PBSs are real tree nodes with zero outgoing edges. Negative
        # children denote terminals, not the ordinary depth-limited frontier.
        boundary=node<0 or int(tree.degrees[node])==0
        if boundary and history.bit_length()<k:
            assert (ply+1)%2==0,'Only complete even blocks hand off'
            root=history.bit_length()-1;node=0
            weights=np.arange(1,attacker.population.updates+1,dtype=float)
            draw=int(np.searchsorted(np.cumsum(weights/weights.sum()),rng.random()))+1
            result=search.solve(root,0,x,y,attacker.population.updates,torch.tensor([draw],device=device),values=False)
            p=result['sampled_policy'][0].cpu();b=result['belief_policy'][0].cpu()
            del result;search.clear();queries+=1
        log(kind='d1_game_action',seat=seat,ply=ply+1,latest_claim=action)
    raise RuntimeError('Increasing-claim trajectory did not terminate')


def assessment(records,complete):
    out=[]
    for seat in (0,1):
        rr=[r for r in records if r['seat']==seat]
        if not rr:out.append(None);continue
        raw=[r['score'] for r in rr];cv=np.asarray([r['controls'] for r in rr])
        # Fixed unit coefficient, declared before any scoring outcomes.
        corrected=[summarize_controlled(raw,cv[:,i:i+1],[1.]) for i in range(cv.shape[1])]
        for value in corrected:
            value['ci_method']='independent trajectories; predeclared unit coefficient (not fitted); normal approximation'
        base=fractional_summary(raw)
        out.append(dict(raw=base,controlled=corrected,
            variance_reduction=[base['variance']/max(v['variance'],1e-30) if base['variance'] is not None else None for v in corrected],
            max_unsupported_mass=max((max(r['unsupported'],default=0.) for r in rr),default=0.)))
    # A time-limited incomplete sample is descriptive, not a fixed-N estimate.
    if not complete:
        for s in out:
            if s:
                s['raw']['ci95']=None
                for v in s['controlled']:v['ci95']=None
    return dict(complete=complete,seats=out,metric='wins against frozen approximate block-D1; not exact exploitability',
                uncertainty='fixed-N trajectory CI conditional on attacker construction; omitted for unfinished pilot')
