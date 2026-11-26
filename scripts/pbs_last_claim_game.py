"""Exact evaluation/derivatives of an imperfect-recall policy family.

A policy observes its own hand, actor and latest claim. The *game* still has
all claims/actions; only the policy class forgets the earlier public sequence.
For a fixed pair of such policies, both-hand payoff matrices and derivatives
are exact DAG recursions. Learning in this restricted family is not CFR with
perfect recall, and carries no equilibrium-convergence guarantee.
"""
import torch


class LastClaimGame:
    def __init__(self,deal,truth):
        self.d,self.t=deal,truth;self.h=deal.shape[0];self.k=truth.shape[-1]
        assert deal.shape[0]==deal.shape[1]
        self.call=1-2*truth.permute(2,0,1)
        self.legal=torch.arange(self.k+1,device=deal.device)[None,:]>torch.arange(self.k+1,device=deal.device)[:,None]
        self.legal[:,0]=True;self.legal[0,0]=False

    def uniform(self):
        row=self.legal.to(self.d.dtype);row/=row.sum(1,keepdim=True)
        return row[None,:,None,:].expand(2,-1,self.h,-1).clone()

    def evaluate(self,policy):
        """P1 utility, unweighted by chance; state index is latest claim + 1."""
        v=self.d.new_zeros((2,self.k+1,self.h,self.h))
        for state in range(self.k, -1,-1):
            if state:
                v[0,state]=policy[0,state,:,0,None]*self.call[state-1]
                v[1,state]=-policy[1,state,None,:,0]*self.call[state-1]
            if state<self.k:
                v[0,state]+=torch.einsum('ia,aij->ij',policy[0,state,:,state+1:],v[1,state+1:])
                v[1,state]+=torch.einsum('ja,aij->ij',policy[1,state,:,state+1:],v[0,state+1:])
        return v

    def derivatives(self,policy,values=None):
        """Exact utility derivatives, plus actual joint occupancy per state.

        Each derivative is for a *behavior probability*, before any softmax or
        simplex parameterization. P2's returned direction maximizes P2 utility.
        """
        v=self.evaluate(policy) if values is None else values
        reach=torch.zeros_like(v);reach[0,0]=self.d
        grad=torch.zeros_like(policy)
        for state in range(self.k+1):
            if state:
                grad[0,state,:,0]=(reach[0,state]*self.call[state-1]).sum(1)
                grad[1,state,:,0]=(reach[1,state]*self.call[state-1]).sum(0)
            if state<self.k:
                grad[0,state,:,state+1:]=torch.einsum('ij,aij->ia',reach[0,state],v[1,state+1:])
                grad[1,state,:,state+1:]=-torch.einsum('ij,aij->ja',reach[1,state],v[0,state+1:])
                reach[1,state+1:]+=policy[0,state,:,state+1:].T[:,:,None]*reach[0,state][None]
                reach[0,state+1:]+=policy[1,state,:,state+1:].T[:,None,:]*reach[1,state][None]
        masses=torch.stack((reach[0].sum(2),reach[1].sum(1)))
        return grad,masses,reach


class LastClaimPolicy:
    def __init__(self,policy,game=None):self.policy=policy;self.seat=None;self.game=game
    def tensor_probabilities(self,histories,actor):
        states=(self.game.indices(histories) if self.game is not None and hasattr(self.game,'indices') else
                torch.tensor([int(h).bit_length() for h in histories],device=self.policy.device))
        return self.policy[actor,states]


class CompactPolicyMixture:
    """Exact behavioral policy of a finite lottery over compact strategies.

    Each seat privately chooses a member at the start. Posterior weights use
    that seat's own action likelihoods for each hand; opponent actions do not
    reveal the private draw beyond the already observed public history.
    This preserves the full history through member weights even though each
    member itself remembers only one/two claims. It is NOT a rowwise average.
    """
    def __init__(self,policies,weights,game=None):
        self.policies=policies;self.weights=weights/weights.sum();self.game=game

    def state(self,history):
        if self.game is not None and hasattr(self.game,'indices'):
            # Index arithmetic only; avoid a GPU synchronization per past ply.
            if not history:return 0
            b=history.bit_length()-1;a=(history^(1<<b)).bit_length()-1
            return self.game.offsets[b]+a+1
        return history.bit_length()

    def tensor_probabilities(self,histories,actor):
        result=[];m,_,_,h,_=self.policies.shape
        prior=self.weights[:,None].expand(m,h)
        for history in map(int,histories):
            reach=prior.clone();prefix=0
            for claim in range(history.bit_length()):
                if not (history>>claim)&1:continue
                if prefix.bit_count()%2==actor:
                    reach=reach*self.policies[:,actor,self.state(prefix),:,claim+1]
                    total=reach.sum(0,keepdim=True)
                    reach=torch.where(total>0,reach/torch.where(total>0,total,1.),prior)
                prefix|=1<<claim
            row=(reach[:,:,None]*self.policies[:,actor,self.state(history)]).sum(0)
            result.append(row)
        return torch.stack(result)


class TwoClaimGame(LastClaimGame):
    """Exact fixed-policy DAG with the two latest public claims remembered.

    All states with the same latest claim are contracted in one batch, sharing
    the child values. This avoids a Python loop over all 2,416 public states.
    Policies still forget older claims and are not perfect-recall strategies.
    """
    def __init__(self,deal,truth):
        super().__init__(deal,truth)
        self.offsets=[1+b*(b+1)//2 for b in range(self.k)]
        self.states=1+self.k*(self.k+1)//2
        self.groups=[];lasts=deal.new_full((self.states,),-1,dtype=torch.long)
        for b in range(-1,self.k):
            start=0 if b<0 else self.offsets[b];count=1 if b<0 else b+1
            children=torch.tensor([self.offsets[c]+b+1 for c in range(b+1,self.k)],device=deal.device)
            self.groups.append((b,slice(start,start+count),children))
            lasts[start:start+count]=b
        self.legal=torch.arange(self.k+1,device=deal.device)[None,:]>lasts[:,None]+1
        self.legal[:,0]=lasts>=0

    def indices(self,histories):
        indices=[]
        for h in map(int,histories):
            if not h:indices.append(0);continue
            b=h.bit_length()-1;a=(h^(1<<b)).bit_length()-1
            indices.append(self.offsets[b]+a+1)
        return torch.tensor(indices,device=self.d.device)

    def evaluate(self,policy):
        v=self.d.new_zeros((2,self.states,self.h,self.h))
        for last,sl,children in reversed(self.groups):
            if last>=0:
                v[0,sl]=policy[0,sl,:,0,None]*self.call[last]
                v[1,sl]=-policy[1,sl,None,:,0]*self.call[last]
            if len(children):
                v[0,sl]+=torch.einsum('lia,aij->lij',policy[0,sl,:,last+2:],v[1,children])
                v[1,sl]+=torch.einsum('lja,aij->lij',policy[1,sl,:,last+2:],v[0,children])
        return v

    def derivatives(self,policy,values=None):
        v=self.evaluate(policy) if values is None else values
        reach=torch.zeros_like(v);reach[0,0]=self.d;grad=torch.zeros_like(policy)
        for last,sl,children in self.groups:
            if last>=0:
                grad[0,sl,:,0]=(reach[0,sl]*self.call[last]).sum(2)
                grad[1,sl,:,0]=(reach[1,sl]*self.call[last]).sum(1)
            if len(children):
                grad[0,sl,:,last+2:]=torch.einsum('lij,aij->lia',reach[0,sl],v[1,children])
                grad[1,sl,:,last+2:]=-torch.einsum('lij,aij->lja',reach[1,sl],v[0,children])
                reach[1,children]+=torch.einsum('lia,lij->aij',policy[0,sl,:,last+2:],reach[0,sl])
                reach[0,children]+=torch.einsum('lja,lij->aij',policy[1,sl,:,last+2:],reach[1,sl])
        masses=torch.stack((reach[0].sum(2),reach[1].sum(1)))
        return grad,masses,reach
