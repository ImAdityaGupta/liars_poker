"""Trainable tabular first two decisions for each seat, neural suffixes thereafter."""
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
from liars_poker.training.hybrid_p2 import HybridP2, save_p2_tables


class NoFrozenDecisions:
    """Keep seed metadata/first-update neural initialization, freeze no actions."""
    def __init__(self,prefix): self.prefix=prefix
    @staticmethod
    def is_fixed(depth): return False
    @staticmethod
    def learned_decision_index(depth): return depth//2
    def manifest(self): return self.prefix.manifest()


class HybridP1:
    def __init__(self,prefix,pairs,weights):
        self.prefix=prefix;self.device=prefix.device
        self.seed=[torch.cat((torch.zeros((126,1),device=self.device),prefix.tables[0]),1),prefix.tables[1]]
        self.regrets=[v.clone() for v in self.seed]
        self.pending=[torch.zeros_like(v) for v in self.seed]
        self.average=[torch.zeros_like(v) for v in self.seed]
        self.row_seen=[torch.zeros(126,device=self.device,dtype=torch.bool),
                       torch.zeros(2346*126,device=self.device,dtype=torch.bool)]
        joint=torch.zeros((126,126),device=self.device,dtype=torch.float64)
        ij=torch.as_tensor(pairs.astype(np.int64),device=self.device)
        joint[ij[:,0],ij[:,1]]=torch.as_tensor(weights,device=self.device)
        cr=torch.tensor(list(combinations(range(69),2)),device=self.device)
        # Prior is in counterfactual units: exclude P1's own earlier opening.
        p2reply=prefix.tables[2][cr[:,0],:,cr[:,1]+1].double()
        second=p2reply @ joint.T
        self.counterfactual_mass=[joint.sum(1).float(),second.float()]
        self.regrets[0].mul_(self.counterfactual_mass[0][:,None].clamp_min(1e-20))
        self.regrets[1].mul_(self.counterfactual_mass[1][:,:,None].clamp_min(1e-20))
        self.roots=(1,1);self.metrics={}

    def keys(self,features,depth):
        p=self.prefix;hand=p.hand_lookup[(features[:,:6].long()*p.hand_codes).sum(1)]
        if depth==0:return hand,torch.full_like(hand,-1)
        claims=features[:,6:75].nonzero(as_tuple=True)[1].reshape(-1,2)
        return p.pairs[claims[:,0],claims[:,1]]*126+hand,claims[:,-1]

    def values_strategy(self,features,depth,legal_mask):
        keys,_=self.keys(features,depth);values=self.regrets[depth//2].reshape(-1,70)[keys]*legal_mask
        total=values.sum(1,keepdim=True)
        return values,torch.where(total>0,values/total.clamp_min(1e-30),legal_mask/legal_mask.sum(1,keepdim=True))

    def begin_iteration(self,roots):
        self.roots=tuple(roots);self.metrics=dict(regret_records=[0,0],average_records=[0,0])
        for v in self.pending:v.zero_()

    def add_regrets(self,features,depth,advantage,path_probability):
        keys,last=self.keys(features,depth)
        legal=self.prefix.cols[None]>last[:,None]+1;legal[:,0]=depth!=0
        values=(advantage/path_probability[:,None].clamp_min(1e-12))*legal
        self.pending[depth//2].reshape(-1,70).index_add_(0,keys,values)
        self.metrics['regret_records'][depth//2]+=len(keys)

    def add_average(self,features,depth,strategy,weights):
        keys,_=self.keys(features,depth)
        unique,inverse=torch.unique(keys,return_inverse=True)
        sums=torch.zeros(len(unique),device=self.device)
        sums.index_add_(0,inverse,weights/self.roots[1])
        first=torch.full((len(unique),),len(keys),device=self.device,dtype=torch.long)
        first.scatter_reduce_(0,inverse,torch.arange(len(keys),device=self.device),reduce='amin')
        self.average[depth//2].reshape(-1,70).index_add_(0,unique,strategy[first]*sums[:,None])
        self.row_seen[depth//2][unique]=True
        self.metrics['average_records'][depth//2]+=len(keys)

    def finish_player(self,player):
        if player!=0:return
        for regret,delta in zip(self.regrets,self.pending):
            if not bool(torch.isfinite(delta).all()):raise FloatingPointError('Nonfinite P1 table update')
            regret.add_(delta,alpha=1/self.roots[0]).clamp_min_(0)
        self.metrics['average_rows']=[int(v.sum()) for v in self.row_seen]

    def average_tables(self):
        tables=[]
        for avg,seed in zip(self.average,self.seed):
            den=avg.sum(-1,keepdim=True)
            tables.append(torch.where(den>0,avg/den.clamp_min(1e-30),seed))
        return [tables[0][:,1:],tables[1]]

    def export(self,directory):
        save_p2_tables(Path(directory)/'p1_tables.pt.zst',[v.cpu() for v in self.average_tables()])

    def state_dict(self):
        return {name:[v.cpu() for v in getattr(self,name)] for name in ('regrets','average','row_seen')}

    def load_state_dict(self,state):
        for name in ('regrets','average','row_seen'):
            for dst,src in zip(getattr(self,name),state[name]):dst.copy_(src)


class HybridBoth:
    def __init__(self,m,r,hands,pairs,weights,device='cuda'):
        self.p2=HybridP2(m,r,hands,pairs,weights,device=device)
        self.prefix=self.p2.prefix
        self.p1=HybridP1(self.prefix,pairs,weights)
    @staticmethod
    def handles(depth):return depth in (0,1,2,3)
    def seat(self,depth):return self.p2 if depth%2 else self.p1
    def values_strategy(self,features,depth,legal):return self.seat(depth).values_strategy(features,depth,legal)
    def begin_iteration(self,roots):
        self.roots=tuple(roots)
        self.p1.begin_iteration(roots);self.p2.begin_iteration(roots)
    def add_regrets(self,features,depth,advantage,path):self.seat(depth).add_regrets(features,depth,advantage,path)
    def add_average(self,features,depth,strategy,weights):self.seat(depth).add_average(features,depth,strategy,weights)
    def finish_player(self,player):
        self.p1.finish_player(player);self.p2.finish_player(player)
        if player==1:
            for seat in (self.p1,self.p2):seat.metrics['average_rows']=[int(v.sum()) for v in seat.row_seen]
    @property
    def metrics(self):return dict(P1=self.p1.metrics,P2=self.p2.metrics)
    def export(self,directory):
        self.p1.export(directory);self.p2.export(directory)
    def state_dict(self):return dict(version=2,P1=self.p1.state_dict(),P2=self.p2.state_dict())
    def load_state_dict(self,state):
        if state['version']!=2:raise ValueError('Need a fully trainable hybrid checkpoint')
        self.p1.load_state_dict(state['P1']);self.p2.load_state_dict(state['P2'])
