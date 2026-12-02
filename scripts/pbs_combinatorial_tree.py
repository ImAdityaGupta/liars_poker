"""Uniform public trees addressed by combinatorial rank, without a mask dict.

Within each ply, histories use colex order: rank(c1,...,cd)=sum C(ci,i).
Appending claim j gives child rank = rank(parent)+C(j,d+1). This reproduces
the resident engine's sorted-mask ordering even when histories exceed 64 bits.
"""
from collections.abc import Sequence
from math import comb
import numpy as np
import torch


class CombinatorialMasks(Sequence):
    def __init__(self,remaining,depth):
        self.remaining=remaining
        self.counts=[comb(remaining,j) for j in range(min(depth,remaining)+1)]
        self.offsets=np.cumsum([0]+self.counts).tolist()

    def __len__(self):return self.offsets[-1]

    def __getitem__(self,index):
        if isinstance(index,slice):return [self[i] for i in range(*index.indices(len(self)))]
        if index<0:index+=len(self)
        if not 0<=index<len(self):raise IndexError(index)
        depth=int(np.searchsorted(self.offsets,index,side='right'))-1
        rank=index-self.offsets[depth];mask=0;upper=self.remaining-1
        for count in range(depth,0,-1):
            while comb(upper,count)>rank:upper-=1
            mask|=1<<upper;rank-=comb(upper,count);upper-=1
        assert rank==0
        return mask


class CombinatorialTree:
    def __init__(self,k,last,actor,device,base_depth=4,extensions=()):
        if extensions:raise ValueError('Uniform topology only; append growth uses a separate overlay')
        if base_depth<2 or base_depth%2:raise ValueError('Even public depth required')
        self.k,self.last,self.actor,self.device=k,last,actor,torch.device(device)
        self.base_depth,self.extensions=base_depth,()
        n=k-last-1;self.depth=min(n,base_depth);self.masks=CombinatorialMasks(n,self.depth)
        self.n=len(self.masks);off=self.masks.offsets
        levels=[];lasts=[];depths=[];degrees=[]
        for depth in range(self.depth+1):
            if depth:
                ll=np.repeat(np.arange(depth-1,n,dtype=np.int64),[comb(j,depth-1) for j in range(depth-1,n)])
            else:ll=np.array([-1],np.int64)
            public_last=ll+last+1
            expanded=depth<base_depth
            degree=(k-public_last) if expanded else (public_last==k-1).astype(np.int64)
            if depth==0 and last<0:degree[0]-=1
            lasts.append(public_last);depths.append(np.full(len(ll),depth,np.int64));degrees.append(degree)
            levels.append(ll)
        lasts=np.concatenate(lasts);depths=np.concatenate(depths);degrees=np.concatenate(degrees)
        actors=(actor+depths)%2
        offsets=np.cumsum(np.r_[0,degrees[:-1]])
        self.e=int(degrees.sum())
        parent=np.repeat(np.arange(self.n,dtype=np.int64),degrees)
        within=np.arange(self.e,dtype=np.int64)-offsets[parent]
        column=np.where(within==0,0,lasts[parent]+within+1)
        if last<0:
            opening=parent==0;column[opening]=within[opening]+1
        child=np.full(self.e,-1,np.int64)
        for depth in range(self.depth):
            edges=np.flatnonzero((depths[parent]==depth)&(column>0))
            claim=column[edges]-last-2
            table=np.array([comb(j,depth+1) for j in range(n)],dtype=np.int64)
            child[edges]=off[depth+1]+parent[edges]-off[depth]+table[claim]
        boundary=np.flatnonzero((depths==base_depth)&(lasts<k-1))
        edge_actor=actors[parent];edge_depth=depths[parent]
        def ids(z):return torch.from_numpy(np.asarray(z,dtype=np.int64)).to(self.device)
        for name,z in dict(lasts=lasts,actors=actors,parent=parent,child=child,column=column,boundary=boundary,
                           degrees=degrees,offsets=offsets).items():setattr(self,name,ids(z))
        seats=[np.flatnonzero(edge_actor==s) for s in (0,1)]
        local=np.empty(self.e,np.int64)
        for ee in seats:local[ee]=np.arange(len(ee))
        self.local=ids(local);self.seat_edges=list(map(ids,seats))
        self.parents=[ids(parent[ee]) for ee in seats]
        self.anchor=[ids(local[offsets[parent[ee]]]) for ee in seats]
        self.levels=[]
        for depth in range(self.depth+1):
            ee=np.flatnonzero(edge_depth==depth);cc=ee[column[ee]==0];rr=ee[column[ee]>0]
            claims=lasts[parent[cc]]
            self.levels.append(dict(actor=(actor+depth)%2,edges=ids(ee),raises=ids(rr),nodes=ids(np.flatnonzero(depths==depth)),
                calls=[(int(c),ids(cc[claims==c])) for c in np.unique(claims)],local=ids(local[ee]),
                raise_local=ids(local[rr]),active_nodes=ids(np.unique(parent[ee]))))
        self.decision_nodes=[];self.decision_parent=[]
        for ee in seats:
            nodes,inverse=np.unique(parent[ee],return_inverse=True)
            self.decision_nodes.append(ids(nodes));self.decision_parent.append(ids(inverse))
