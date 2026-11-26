import numpy as np
import torch
from scripts.pbs_surrogate_attacker import SurrogatePopulation
from scripts.pbs_general_block_response import Topology
from scripts.pbs_block_response_service import BlockD1
from scripts.pbs_gsg_search import GSGTree


class Fixed:
    def __init__(self,k,h):self.k=k;self.h=h
    def tensor_probabilities(self,histories,actor):
        out=torch.zeros(len(histories),self.h,self.k+1,dtype=torch.float64)
        for i,history in enumerate(histories):
            cols=([0] if history else [])+list(range(history.bit_length()+1,self.k+1))
            for hand in range(self.h):
                w=torch.tensor([1+(a+hand)%4 for a in cols],dtype=torch.float64)
                out[i,hand,cols]=w/w.sum()
        return out


def fixture():
    k,h=7,3;tree=GSGTree(k,-1,0,'cpu',4,[15]);topo=Topology(tree)
    d=torch.tensor([[1.,2.,0.],[2.,1.,1.],[0.,1.,3.]])
    t=torch.tensor(np.random.default_rng(41).integers(0,2,(h,h,k)),dtype=torch.float32)
    t=(t+t.transpose(0,1)>0).float()
    rng=np.random.default_rng(19);pol=[];mom=[]
    for it in range(3):
        p=np.zeros((tree.e,h));r=np.ones((len(topo.masks),h,2))
        for n in range(len(topo.masks)):
            ee=topo.outgoing(n)
            if not ee:continue
            a=rng.random((len(ee),h));a/=a.sum(0);p[ee]=a
            for e in ee:
                child=int(tree.child[e])
                if child>=0:r[child]=r[n];r[child,:,topo.actors[n]]*=p[e]
        own=np.stack([r[topo.parent[e],:,topo.actors[topo.parent[e]]] for e in range(tree.e)])
        pol.append(p);mom.append(p*own)
    mean=torch.tensor(np.average(mom,axis=0,weights=[1,2,3]),dtype=torch.float64)
    return d,t,topo,mean,pol


def test_surrogate_reach_and_behavior_match_explicit_hidden_mixture():
    d,t,topo,mean,pol=fixture();fixed=Fixed(7,3)
    for seat in (0,1):
        pop=SurrogatePopulation(d,t,fixed,seat,topo,mean)
        hs=list(range(128));pop.query(hs)
        for history in hs:
            node,path,boundary=topo.route(0,history)
            weight=np.stack([np.prod([p[e] for actor,e in path if actor==seat],axis=0) if any(a==seat for a,e in path) else np.ones(3) for p in pol])
            if boundary is not None:
                cur=boundary
                for c in range(7):
                    if (history^boundary)>>c&1:
                        if cur.bit_count()%2==seat:weight*=fixed.tensor_probabilities([cur],seat)[0,:,c+1].numpy()
                        cur|=1<<c
            expected=np.average(weight,axis=0,weights=[1,2,3])
            np.testing.assert_allclose(pop.reaches[history],expected,atol=1e-12)
            if history.bit_count()%2==seat:
                if boundary is None:
                    ee=topo.outgoing(node);num=sum((i+1)*weight[i][None]*pol[i][ee] for i in range(3))/6
                    np.testing.assert_allclose(pop.probs[history][:,topo.column[ee]],(num/expected[None]).T,atol=1e-12)
                else:np.testing.assert_allclose(pop.probs[history],fixed.tensor_probabilities([history],seat)[0],atol=1e-12)


def test_d1_values_equal_explicit_private_hand_integration():
    d,t,topo,mean,pol=fixture();fixed=Fixed(7,3)
    for seat in (0,1):
        pop=SurrogatePopulation(d,t,fixed,seat,topo,mean);att=BlockD1(pop)
        for history in (0,1,3,7,15,31):
            if history.bit_count()%2==seat:continue
            choices=att.choices([history])[0];mass=d.double().numpy()*pop.reaches[history][None];mass/=mass.sum(1,keepdims=True)
            expected=np.full((3,8),-np.inf)
            for hand in range(3):
                if history:expected[hand,0]=sum(mass[hand,y]*(1-float(t[hand,y,history.bit_length()-1])) for y in range(3))
                for a in range(history.bit_length(),7):
                    reply=pop.probs[history|(1<<a)]
                    expected[hand,a+1]=sum(mass[hand,y]*(reply[y,0]*float(t[hand,y,a])+sum(reply[y,b+1]*(1-float(t[hand,y,b])) for b in range(7))) for y in range(3))
            np.testing.assert_allclose(att.q[history],expected,atol=1e-12)
            np.testing.assert_array_equal(choices,expected.argmax(1))
