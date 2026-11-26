"""Small shared-hand value model with exact blocker-weighted messages.

Two message-passing rounds expose conditional opponent-hand information to
each own-hand output. Full probability inputs remain available as context.
This is an isolated representation screen, not a new production default.
"""
import torch
from torch import nn


class HandMessages(nn.Module):
    def __init__(self,input_size,deal,k,hand_features,width=32):
        super().__init__();self.h=len(deal);self.k=k;self.width=width
        self.register_buffer('deal',deal);self.register_buffer('hand_features',hand_features)
        self.register_buffer('seat_ids',deal.new_tensor([0.,1.]))
        self.context=nn.Sequential(nn.Linear(input_size,128),nn.SiLU(),nn.Linear(128,2*width))
        self.hand=nn.Linear(hand_features.shape[-1],width,bias=False)
        self.local=nn.Linear(5,width,bias=False)
        self.updates=nn.ModuleList([nn.Sequential(nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,width)) for _ in range(2)])
        self.out=nn.Linear(width,1);nn.init.zeros_(self.out.weight);nn.init.zeros_(self.out.bias)

    def conditional(self,opponent,values,transpose=False):
        matrix=self.deal.T if transpose else self.deal
        n,h,w=values.shape
        weighted=(opponent[:,:,None]*values).permute(1,0,2).reshape(h,-1)
        value=(matrix@weighted).reshape(h,n,w).permute(1,0,2)
        mass=opponent@matrix.T
        return value/mass[:,:,None].clamp_min(1e-30)

    def forward(self,f):
        n=len(f);h=self.h;start=self.k+3;mp=start+2*h+54
        last=f[:,:self.k+1].argmax(1)
        own=torch.stack((f[:,start:start+h],f[:,start+h:start+2*h]),1)
        posterior=torch.stack((f[:,mp:mp+h],f[:,mp+h:mp+2*h]),1)
        base=f[:,-2*h:].reshape(n,2,h)
        seat=self.seat_ids[None,:,None].expand(n,-1,h)
        z=self.context(f).reshape(n,2,1,self.width)+self.hand(self.hand_features[last])[:,None]
        local=torch.stack((own,torch.log1p(h*own),posterior,base,seat),-1)
        z=torch.nn.functional.silu(z+self.local(local))
        for layer in self.updates:
            message=torch.stack((self.conditional(own[:,1],z[:,1]),self.conditional(own[:,0],z[:,0],True)),1)
            z=torch.nn.functional.silu(z+layer(torch.cat((z,message),-1)))
        return self.out(z).reshape(n,2*h)
