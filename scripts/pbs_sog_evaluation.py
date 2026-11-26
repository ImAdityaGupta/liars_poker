"""Actual-policy D1 and integrated-hand matches for deterministic SoG agents."""
from types import SimpleNamespace
import numpy as np
import torch
from scripts.pbs_block_response_service import BlockD1


class ActualPopulation:
    def __init__(self,policy):
        self.policy=policy;self.seat=policy.seat
        self.search=SimpleNamespace(d=policy.search.d,t=policy.search.t)
        self.h=len(self.search.d);self.k=self.search.t.shape[-1];self.store=None
        self.reaches={0:np.ones(self.h)};self.probs={}

    def query(self,histories):
        missing=set()
        for h in map(int,histories):
            while h not in self.probs:
                missing.add(h)
                if h==0:break
                h^=1<<(h.bit_length()-1)
        for depth in sorted({h.bit_count() for h in missing}):
            hs=sorted(h for h in missing if h.bit_count()==depth)
            for h in hs:
                if h not in self.reaches:
                    prior=h^(1<<(h.bit_length()-1));r=self.reaches[prior].copy()
                    if prior.bit_count()%2==self.seat:r*=self.probs[prior][:,h.bit_length()]
                    self.reaches[h]=r
            if depth%2==self.seat:
                values=self.policy.tensor_probabilities(hs,self.seat).double().cpu().numpy()
                for h,p in zip(hs,values):self.probs[h]=p
            else:
                empty=np.zeros((self.h,self.k+1))
                for h in hs:self.probs[h]=empty


class ActualD1:
    def __init__(self,target):self.attack=BlockD1(ActualPopulation(target))
    def tensor_probabilities(self,histories,actor):
        pop=self.attack.population
        assert actor!=pop.seat
        a=torch.as_tensor(self.attack.choices(histories),device=pop.search.d.device)
        return torch.nn.functional.one_hot(a,pop.k+1).to(pop.search.d.dtype)


@torch.no_grad()
def play(d,t,players,rng,control=None,tracked=0):
    """One public trajectory, all compatible hands integrated exactly.

    Action control uses an auxiliary hybrid rollout model; it never supplies
    defender action probabilities or attacker choices.
    """
    from scripts.pbs30_range_eval import action_marginal,condition_action
    from scripts.pbs_match_controls import action_correction
    joint=d.double()[None]/d.sum();history=0;correction=0.;actions=[]
    for ply in range(t.shape[-1]+1):
        actor=history.bit_count()%2;last=history.bit_length()-1
        p=players[actor].tensor_probabilities([history],actor).transpose(1,2)
        prob=action_marginal(joint,p,actor);prob/=prob.sum(1,keepdim=True)
        a=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),t.shape[-1])
        if control is not None:
            columns=torch.arange(t.shape[-1]+1,device=d.device)[None]
            legal=columns>last+1;legal[:,0]=last>=0
            values=control.baselines([history],joint,p,prob,columns,legal,
                torch.tensor([last],device=d.device),actor,torch.tensor([tracked],device=d.device))
            correction+=float(action_correction(prob,values,torch.tensor([a],device=d.device))[0,0])
        joint=condition_action(joint,p[:,a].double(),actor);actions.append(a)
        if a==0:
            wins=t[:,:,last].double() if actor==1 else 1-t[:,:,last].double()
            p1=float((joint[0]*wins).sum());score=p1 if tracked==0 else 1-p1
            return dict(score=score,controlled=score+correction,plies=ply+1,actions=actions)
        history|=1<<(a-1)
    raise RuntimeError('Increasing-claim game did not terminate')
