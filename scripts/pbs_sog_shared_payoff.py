"""A shared scalar payoff model compiled into a coherent continuation game.

Unlike a PBS value network, this model sees a hypothetical pair of hands and
the last claim, and supplies one zero-sum payoff. Belief-conditioned values
and the CALL choice are computed by the game. No private opponent hand is
ever supplied to the deployed policy's action-selection API.
"""
import torch
from torch import nn
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue


class SharedPayoff(nn.Module):
    def __init__(self,d,t,counts,claim_features,width=32):
        super().__init__();self.register_buffer('deal',d)
        self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        self.register_buffer('hands',torch.nn.functional.one_hot(counts.long(),5).to(d).flatten(1))
        self.register_buffer('claims',claim_features.to(d))
        self.own=nn.Linear(self.hands.shape[1],width,bias=False).to(d)
        self.other=nn.Linear(self.hands.shape[1],width,bias=False).to(d)
        self.claim=nn.Linear(self.claims.shape[1],width).to(d)
        self.out=nn.Linear(width,1).to(d)
        nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def correction(self,last):
        hidden=(self.own(self.hands)[None,:,None]+self.other(self.hands)[None,None,:]
                +self.claim(self.claims[last])[:,None,None])
        return self.out(torch.nn.functional.silu(hidden)).squeeze(-1)

    def predict(self,last,x,y,actor,bounded=True):
        unique,inverse=torch.unique(last,return_inverse=True)
        utility=self.call_utility[unique]+self.correction(unique)
        if bounded:utility=utility.clamp(-1,1)
        u=(utility*self.deal[None])[inverse];exact=self.call_utility[last]*self.deal[None]
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        vc=torch.bmm(exact,other[:,:,None]).squeeze(-1)
        vl=torch.bmm(u,other[:,:,None]).squeeze(-1);choose=(vl>=vc).to(x.dtype)
        va=torch.maximum(vc,vl)/(other@self.deal.T).clamp_min(1e-30)
        vo=-(torch.bmm((own*choose)[:,None],u)+torch.bmm((own*(1-choose))[:,None],exact)).squeeze(1)
        vo=vo/(own@self.deal).clamp_min(1e-30)
        return torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)

    @torch.no_grad()
    def compiled(self,truth):
        result=ChoiceMatrixValue(self.deal,truth)
        for start in range(0,len(self.claims),8):
            ids=torch.arange(start,min(start+8,len(self.claims)),device=self.deal.device)
            result.correction[ids]=self.correction(ids)
        result.prepare();return result
