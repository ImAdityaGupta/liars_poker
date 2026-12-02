"""Exact index/order checks for implicit uniform topology, including >64 bits."""
import time
import torch
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_six_common import OUT,atomic,event


def main():
    rows=[]
    for k,last,depth in [(7,-1,2),(9,-1,6),(9,3,4),(9,7,4),(69,-1,2),(69,1,4)]:
        start=time.perf_counter();a=CombinatorialTree(k,last,0,'cpu',depth)
        seconds=time.perf_counter()-start;b=LargeTree(k,last,0,'cpu',depth,[])
        assert len(a.masks)==len(b.masks)
        for i in range(min(100,len(a.masks))):assert a.masks[i]==b.masks[i]
        for i in range(0,len(a.masks),max(1,len(a.masks)//1000)):assert a.masks[i]==b.masks[i]
        for name in ('lasts','actors','parent','child','column','boundary','degrees','offsets','local'):
            assert torch.equal(getattr(a,name),getattr(b,name)),(k,last,depth,name)
        for name in ('seat_edges','parents','anchor','decision_nodes','decision_parent'):
            assert all(torch.equal(x,y) for x,y in zip(getattr(a,name),getattr(b,name))),(k,last,depth,name)
        rows.append(dict(k=k,last=last,depth=depth,nodes=a.n,edges=a.e,seconds=seconds))
        event(stage='combinatorial_topology_passed',**rows[-1])
    atomic(OUT/'topology_parity.json',dict(passed=True,rows=rows))


if __name__=='__main__':main()
