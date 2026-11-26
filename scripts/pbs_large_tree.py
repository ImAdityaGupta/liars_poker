"""Identical public topology, with vectorized construction of GPU indices."""
import numpy as np
import torch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_rectangular_search import topology_spec


class LargeTree(GSGTree):
    def __init__(self,k,last,actor,device,base_depth=2,extensions=()):
        self.k,self.last,self.actor=k,last,actor
        self.base_depth,self.extensions=base_depth,tuple(sorted(set(extensions)))
        raw=topology_spec(k,last,actor,base_depth,self.extensions)
        self.masks=raw[0];self.n=len(self.masks);self.device=torch.device(device)
        depth=np.fromiter((m.bit_count() for m in self.masks),np.int64,count=self.n)
        self.depth=int(depth.max())
        arrays=[np.asarray(v,dtype=np.int64) for v in raw[1:]]
        lasts,actors,parent,child,column,boundary,degrees=arrays
        def ids(a):return torch.from_numpy(np.asarray(a,dtype=np.int64)).to(self.device)
        self.lasts,self.actors,self.parent,self.child,self.column,self.boundary,self.degrees=map(ids,arrays)
        self.e=len(parent)
        offsets=np.empty(self.n,dtype=np.int64);offsets[0]=0
        np.cumsum(degrees[:-1],out=offsets[1:]);self.offsets=ids(offsets)
        edge_actor=actors[parent];edge_depth=depth[parent]
        seat_edges=[np.flatnonzero(edge_actor==s) for s in (0,1)]
        local=np.empty(self.e,dtype=np.int64)
        for ee in seat_edges:local[ee]=np.arange(len(ee))
        self.seat_edges=list(map(ids,seat_edges));self.local=ids(local)
        self.parents=[ids(parent[ee]) for ee in seat_edges]
        self.anchor=[ids(local[offsets[parent[ee]]]) for ee in seat_edges]
        self.levels=[]
        for level in range(self.depth+1):
            ee=np.flatnonzero(edge_depth==level)
            cc=ee[column[ee]==0];rr=ee[column[ee]!=0];claims=lasts[parent[cc]]
            groups=[(int(c),ids(cc[claims==c])) for c in np.unique(claims)]
            self.levels.append(dict(actor=(actor+level)%2,edges=ids(ee),raises=ids(rr),
                nodes=ids(np.flatnonzero(depth==level)),calls=groups,
                local=ids(local[ee]),raise_local=ids(local[rr]),active_nodes=ids(np.unique(parent[ee]))))
        self.decision_nodes=[];self.decision_parent=[]
        for ee in seat_edges:
            nodes,inverse=np.unique(parent[ee],return_inverse=True)
            self.decision_nodes.append(ids(nodes));self.decision_parent.append(ids(inverse))
        assert np.all(depth[boundary]%2==0)
