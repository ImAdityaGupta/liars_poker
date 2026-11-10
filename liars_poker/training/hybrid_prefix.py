"""Packed, spec-aware CFR+ prefix: two trainable decisions per seat."""
from itertools import combinations_with_replacement
from math import comb
from pathlib import Path
import torch
from torch import nn
from liars_poker.env import rules_for_spec


class PrefixLayout(nn.Module):
    def __init__(self, spec, depth, device):
        super().__init__()
        if spec.allow_exact or not spec.suit_symmetry or depth not in range(4):
            raise ValueError('Four-move hybrid requires rank-only hands and Call terminals')
        self.depth, self.ranks = depth, spec.ranks
        self.k = len(rules_for_spec(spec).claims)
        size = spec.hand_size_for(depth % 2)
        counts = []
        for hand in combinations_with_replacement(range(spec.ranks), size):
            row = [hand.count(r) for r in range(spec.ranks)]
            if max(row) <= spec.suits:
                counts.append(row)
        self.h = len(counts)
        codes = torch.tensor([(size+1)**r for r in range(spec.ranks)], device=device)
        lookup = torch.full(((size+1)**spec.ranks,), -1, device=device, dtype=torch.long)
        lookup[(torch.tensor(counts, device=device)*codes).sum(1)] = torch.arange(self.h,device=device)
        self.register_buffer('codes', codes)
        self.register_buffer('lookup', lookup)
        choose = [[comb(c,j+1) if c>=j+1 else 0 for c in range(self.k)] for j in range(4)]
        self.register_buffer('choose', torch.tensor(choose,device=device))
        # Colexicographic histories grouped by their last claim. Each row stores
        # Call followed by the strictly higher claims; the opening has no Call.
        widths = ([self.k] if depth == 0 else
                  [self.k-last for last in range(depth-1,self.k)
                   for _ in range(comb(last,depth-1))])
        widths = torch.tensor(widths,device=device,dtype=torch.long)
        self.entries = int(widths.sum())*self.h
        self.register_buffer('starts', torch.cat((widths.new_zeros(1),(widths*self.h).cumsum(0)[:-1])))
        self.register_buffer('cols',torch.arange(self.k+1,device=device))

    def indices(self, features):
        hand = self.lookup[(features[:,:self.ranks].long()*self.codes).sum(1)]
        if self.depth:
            claims = features[:,self.ranks:self.ranks+self.k].nonzero(as_tuple=True)[1].reshape(-1,self.depth)
            history = self.choose[torch.arange(self.depth,device=features.device)[None],claims].sum(1)
            last = claims[:,-1]
            width = self.k-last
            local = torch.where(self.cols[None]==0,0,self.cols[None]-last[:,None]-1)
            legal = (self.cols[None]==0)|(self.cols[None]>last[:,None]+1)
        else:
            history = torch.zeros_like(hand)
            width = torch.full_like(hand,self.k)
            local = (self.cols[None]-1).expand(len(hand),-1)
            legal = (self.cols[None]>0).expand(len(hand),-1)
        local = local.clamp_min(0).minimum(width[:,None]-1)
        return self.starts[history,None]+hand[:,None]*width[:,None]+local, legal

    def probs(self, table, features):
        indices,legal=self.indices(features)
        values=table[indices]*legal
        total=values.sum(1,keepdim=True)
        probs=torch.where(total>0,values/total.clamp_min(1e-30),legal/legal.sum(1,keepdim=True))
        return values,probs


class HybridPrefix:
    def __init__(self,spec,device):
        self.spec=spec
        self.layouts=[PrefixLayout(spec,d,device) for d in range(4)]
        self.regrets=[torch.zeros(l.entries,device=device) for l in self.layouts]
        self.pending=[torch.zeros_like(v) for v in self.regrets]
        self.average=[torch.zeros_like(v) for v in self.regrets]
        self.roots=(1,1)

    @staticmethod
    def handles(depth):return 0<=depth<4

    def values_strategy(self,features,depth,legal_mask):
        return self.layouts[depth].probs(self.regrets[depth],features)

    def begin_iteration(self,roots):
        self.roots=tuple(roots)
        for v in self.pending:v.zero_()

    def add_regrets(self,features,depth,advantage,path_probability):
        indices,legal=self.layouts[depth].indices(features)
        delta=advantage/path_probability[:,None].clamp_min(1e-12)
        self.pending[depth].index_add_(0,indices[legal],delta[legal])

    def add_average(self,features,depth,strategy,weights):
        indices,legal=self.layouts[depth].indices(features)
        values=strategy*(weights/self.roots[1-depth%2])[:,None]
        self.average[depth].index_add_(0,indices[legal],values[legal])

    def finish_player(self,player):
        for d in range(player,4,2):
            delta=self.pending[d]
            if not bool(torch.isfinite(delta).all()):raise FloatingPointError('Nonfinite prefix regret')
            self.regrets[d].add_(delta,alpha=1/self.roots[player]).clamp_min_(0)

    def state_dict(self):
        return dict(version='packed-prefix-v1',spec=self.spec.to_dict(),
                    regrets=[v.cpu() for v in self.regrets],average=[v.cpu() for v in self.average])

    def load_state_dict(self,state):
        if state['version']!='packed-prefix-v1' or state['spec']!=self.spec.to_dict():
            raise ValueError('Wrong hybrid prefix checkpoint')
        for name in ('regrets','average'):
            for dst,src in zip(getattr(self,name),state[name]):dst.copy_(src)

    def export(self,directory):
        from liars_poker.training.prefix_storage import save_prefix
        save_prefix(directory,dict(version='packed-prefix-v1',spec=self.spec.to_dict(),
                                   average=self.average))


class PrefixModel(nn.Module):
    """Normal neural logits after move four; exact average-table logits before."""
    def __init__(self,network,spec,seat,tables):
        super().__init__()
        self.network=network;self.seat=seat;self.ranks=spec.ranks
        self.k=len(rules_for_spec(spec).claims)
        self.layouts=nn.ModuleList([PrefixLayout(spec,d,'cpu') for d in range(seat,4,2)])
        for d in range(seat,4,2):self.register_buffer('table_'+str(d),tables[d])

    def forward(self,x):
        depths=x[:,self.ranks:self.ranks+self.k].sum(1).long()
        out=x.new_empty((len(x),self.k+1))
        suffix=depths>=4
        if suffix.any():out[suffix]=self.network(x[suffix])
        for layout in self.layouts:
            mask=depths==layout.depth
            if mask.any():
                _,probs=layout.probs(getattr(self,'table_'+str(layout.depth)),x[mask])
                out[mask]=probs.log()
        if ((depths%2)!=self.seat).any():raise ValueError('Wrong acting seat for prefix query')
        return out


def attach_published_prefix(policy,directory):
    path=Path(directory)/'hybrid_prefix.pt'
    if not path.exists():return policy
    from liars_poker.training.prefix_storage import load_prefix
    state=load_prefix(directory)
    if state['version']!='packed-prefix-v1' or state['spec']!=policy.spec.to_dict():
        raise ValueError('Published hybrid spec mismatch')
    policy.model_p1=PrefixModel(policy.model_p1,policy.spec,0,state['average']).to(policy.device)
    policy.model_p2=PrefixModel(policy.model_p2,policy.spec,1,state['average']).to(policy.device)
    return policy
