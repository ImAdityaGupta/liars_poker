"""Exact restricted best response using every known edge of a frozen opening.

The attacker may CALL or raise to a known defender decision. Raising into an
unknown defender continuation is forbidden. If the opening ends on an attacker
turn, CALL is forced. Thus the defender never uses an unknown continuation.
Global own-realization moments correctly integrate its private iteration.
"""
import time
import numpy as np
import torch


class KnownOpeningAttack:
    def __init__(self,topology,mean,d,truth,defender,chunk=4096):
        self.topo,self.mean,self.seat,self.chunk=topology,mean,defender,chunk
        self.h=len(d);self.n=len(topology.masks)
        self.parent=torch.from_numpy(topology.parent.copy())
        self.column=torch.from_numpy(topology.column.copy())
        self.degrees=torch.from_numpy(topology.degree.copy())
        self.last=torch.tensor([m.bit_length()-1 for m in topology.masks])
        self.depth=torch.tensor([m.bit_count() for m in topology.masks])
        self.child=torch.full_like(self.parent,-1)
        raises=(self.column>0).nonzero().flatten()
        # Public histories can exceed 64 bits; numpy scalar shifts overflow.
        self.child[raises]=torch.tensor([topology.index[topology.masks[topology.parent[e]]|(1<<(int(topology.column[e])-1))] for e in raises.tolist()])
        self.incoming=torch.full((self.n,),-1,dtype=torch.long);self.incoming[self.child[raises]]=raises
        d=d.double()/d.double().sum();truth=truth.double().permute(2,0,1)
        self.true=d[None]*truth;self.false=d[None]*(1-truth)
        if defender==1:self.true=self.true.transpose(1,2).contiguous();self.false=self.false.transpose(1,2).contiguous()

    def contract(self,rows,claims,true):
        out=torch.empty(len(rows),self.h,dtype=torch.float64)
        matrices=self.true if true else self.false
        for claim in claims.unique().tolist():
            ids=(claims==claim).nonzero().flatten()
            for ix in ids.split(self.chunk):out[ix]=self.mean[rows[ix]].double()@matrices[claim]
        return out

    @torch.no_grad()
    def solve(self,log=None):
        started=time.perf_counter();value=torch.zeros(self.n,self.h,dtype=torch.float64)
        counts=[]
        for depth in reversed(range(int(self.depth.max())+1)):
            nodes=(self.depth==depth).nonzero().flatten()
            if not len(nodes):continue
            edges=(self.depth[self.parent]==depth).nonzero().flatten()
            if not len(edges):continue
            actor=depth%2;target=actor==self.seat
            v=torch.zeros(len(nodes),self.h,dtype=torch.float64) if target else torch.full((len(nodes),self.h),-torch.inf,dtype=torch.float64)
            permitted=0
            for ee in edges.split(self.chunk):
                col=self.column[ee];par=self.parent[ee];calls=col==0;rr=~calls
                q=torch.zeros(len(ee),self.h,dtype=torch.float64) if target else torch.full((len(ee),self.h),-torch.inf,dtype=torch.float64)
                if calls.any():
                    rows=ee[calls] if target else self.incoming[par[calls]]
                    assert bool((rows>=0).all())
                    q[calls]=self.contract(rows,self.last[par[calls]],target)
                if rr.any():
                    child=self.child[ee[rr]];known=self.degrees[child]>0;ids=rr.nonzero().flatten()
                    q[ids[known]]=value[child[known]]
                    if target and (~known).any():
                        # The next actor is the attacker, forced to CALL.
                        q[ids[~known]]=self.contract(ee[ids[~known]],col[ids[~known]]-1,False)
                    permitted+=int(known.sum())
                ix=par-nodes[0]
                if target:v.index_add_(0,ix,q)
                else:v.scatter_reduce_(0,ix[:,None].expand_as(q),q,reduce='amax',include_self=True)
            active=self.degrees[nodes]>0
            assert bool(torch.isfinite(v[active]).all())
            value[nodes[active]]=v[active]
            counts.append(dict(depth=depth,actor=actor,nodes=int(active.sum()),allowed_raises=permitted))
            if log:log(kind='known_opening_level',defender=self.seat,**counts[-1],seconds=time.perf_counter()-started)
        attack=float(value[0].sum());assert -1e-6<=attack<=1+1e-6
        return dict(defender=self.seat,defender_win=1-attack,attacker_win=attack,seconds=time.perf_counter()-started,
            levels=counts,method='Exact restricted best response inside saved opening; CALL before unknown target continuation')
