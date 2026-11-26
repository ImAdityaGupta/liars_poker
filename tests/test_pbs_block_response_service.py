import numpy as np
import pytest
import torch
from scripts.pbs18_core import normalize
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_exact_search import ExactHalfSearch
from scripts.pbs_block_response_service import observe_block, BlockPopulation, BlockD1, BlockQueryStore, OpeningBank
from tests.test_pbs_simple_leaves import tiny


def small_search(middle=2):
    torch.set_num_threads(1);torch.manual_seed(6103)
    d,_,c=tiny()
    t=(torch.rand(3,3,8)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    class Small(ExactHalfSearch):
        def depth(self,last):
            if self.terminal(last):return super().depth(last)
            return 4 if last<0 else middle
    return Small(d,t,HalfCallValue(d,t,c,width=16),terminal_cutoff=1,opening_updates=5)


def traces(s,last,x,y,T):
    if last<0:s.opening_updates=T
    if not s.terminal(last):
        r=s.solve(last,0,x,y,T,values=False,trace=True)
        return r['trace'].reshape(T,-1,s.h if hasattr(s,'h') else len(s.d)),r['belief_trace'].reshape(T,-1,len(s.d))
    rows=[s.solve(last,0,x,y,T,torch.tensor([i]),values=False) for i in range(1,T+1)]
    return tuple(torch.cat([r[k] for r in rows]) for k in ('sampled_policy','belief_policy'))


@pytest.mark.parametrize('middle,last',[(2,0),(4,0),(2,6)])
def test_moments_and_selected_beliefs_match_actual_solver(middle,last):
    s=small_search(middle);tree=s.tree(last,0);T=5
    x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3))
    edges=list(range(tree.e));draws=torch.tensor([2,4])
    got=observe_block(s,last,x,y,T,draws,edges,edges,batch=1)
    for i in range(2):
        ps=[];bs=[]
        for it in range(1,T+1):
            r=s.solve(last,0,x[i:i+1],y[i:i+1],T,torch.tensor([it]),values=False)
            ps.append(r['sampled_policy'][0]);bs.append(r['belief_policy'][0])
        p=torch.stack(ps);b=torch.stack(bs)
        ones=torch.ones(T,3);reach=tree.reaches(p,ones,ones)
        own=torch.where((tree.actors[tree.parent]==0)[None,:,None],reach[0][:,tree.parent],reach[1][:,tree.parent])
        expect=(torch.arange(1,T+1)[:,None,None]*own*p).sum(0)/(T*(T+1)/2)
        torch.testing.assert_close(got.mean[got.inverse[i]],expect,atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(got.sampled[i],p[draws[i]-1],atol=0,rtol=0)
        torch.testing.assert_close(got.belief[i],b[draws[i]-1],atol=0,rtol=0)


@pytest.mark.parametrize('seat,hid',[(1,0),(0,1)])
def test_opening_d1_matches_explicit_hidden_iterate_enumeration(seat,hid):
    s=small_search();T=5;root=torch.full((1,3),1/3)
    p,_=traces(s,-1,root,root,T)
    tree=s.tree(-1,0);weights=torch.arange(1,T+1).double();weights/=weights.sum()
    pop=BlockPopulation(s,seat,T,particles=3);att=BlockD1(pop)
    got=att.choices([hid]);d,t=s.d.double(),s.t.double()
    def edge(history,col):
        _,node=pop.node(0,history);off=int(tree.offsets[node]);deg=int(tree.degrees[node])
        return off+tree.column[off:off+deg].tolist().index(col)
    def own(history):
        out=torch.ones(T,3,dtype=torch.float64)
        for actor,e in pop.path(0,history):
            if actor==seat:out*=p[:,e].double()
        return out
    reach=own(hid);mass=weights[:,None,None]*d[None]*reach[:,None,:]
    den=mass.sum((0,2));q=torch.full((3,9),-torch.inf,dtype=torch.float64)
    if hid:q[:,0]=(mass*(1-t[:,:,hid.bit_length()-1])).sum((0,2))/den
    for a in range(hid.bit_length(),8):
        h=hid|(1<<a);_,n=pop.node(0,h);off=int(tree.offsets[n]);deg=int(tree.degrees[n])
        value=torch.zeros(T,3,3,dtype=torch.float64)
        for e in range(off,off+deg):
            col=int(tree.column[e]);payoff=t[:,:,a] if col==0 else 1-t[:,:,col-1]
            value+=p[:,e,None,:].double()*payoff
        q[:,a+1]=(mass*value).sum((0,2))/den
    np.testing.assert_allclose(att.q[hid],q.numpy(),atol=3e-7)
    np.testing.assert_array_equal(got[0],q.argmax(1).numpy())
    before=pop.observations;att.choices([hid]);assert before==pop.observations


def test_boundary_uses_matching_beliefs_and_preserves_exact_enumerated_past():
    s=small_search();T=4;P=10;hid=7;root=torch.full((1,3),1/3)
    p,b=traces(s,-1,root,root,T);tree=s.tree(-1,0)
    pop=BlockPopulation(s,0,T,particles=P,root_mean=True)
    pop.draw_bank=lambda h:torch.tensor([1,2,2,3,3,3,4,4,4,4])
    att=BlockD1(pop);att.choices([hid])
    weights=torch.arange(1,T+1).double()/10
    own=torch.ones(T,3,dtype=torch.float64)
    for actor,e in pop.path(0,hid):
        if actor==0:own*=p[:,e].double()
    d,t=s.d.double(),s.t.double();mass=d*torch.sum(weights[:,None]*own,0)[None]
    mass/=mass.sum(1,keepdim=True)
    for a in range(3,8):
        child=hid|(1<<a);x=root.expand(T,-1).clone();y=x.clone();likelihood=torch.ones(T,3,dtype=torch.float64)
        for actor,e in pop.path(0,child):
            if actor==0:x=valid_range(x*b[:,e]);likelihood*=p[:,e].double()
            else:y=valid_range(y*b[:,e])
        # Compare actual transition inputs before testing response values.
        xx,yy,oo=pop.states[child];ix=pop.draw_bank(0)-1
        torch.testing.assert_close(xx,x[ix],atol=0,rtol=0)
        torch.testing.assert_close(yy,y[ix],atol=0,rtol=0)
        rows=[]
        for i in range(T):
            tr,_=traces(s,a,x[i:i+1],y[i:i+1],T)
            node=s.tree(a,0);degree=int(node.degrees[0])
            avg=(tr[:,:degree].double()*weights[:,None,None]).sum(0)
            rows.append(avg)
        moment=(torch.stack(rows)*likelihood[:,None]*weights[:,None,None]).sum(0)
        pi=moment/moment.sum(0).clamp_min(1e-300)[None]
        value=torch.zeros(3,3,dtype=torch.float64)
        cols=s.tree(a,0).column[:len(pi)]
        for j,col in enumerate(cols.tolist()):
            value+=pi[j,None,:]*(t[:,:,a] if col==0 else 1-t[:,:,col-1])
        expected=(mass*value).sum(1)
        np.testing.assert_allclose(att.q[hid][:,a+1],expected.numpy(),atol=5e-7)


def test_cache_roundtrip_69_bit_histories_and_identity(tmp_path):
    path=tmp_path/'queries.sqlite';hid=(1<<68)|3
    store=BlockQueryStore(path,dict(target='half',updates=512))
    a=np.arange(12).reshape(3,4);store.put('decision',hid,a,a/10);store.close()
    store=BlockQueryStore(path,dict(target='half',updates=512))
    aa,bb=store.get('decision',hid);np.testing.assert_array_equal(aa,a);np.testing.assert_array_equal(bb,a/10)
    assert store.get('decision',hid+1) is None
    store.close()
    with pytest.raises(ValueError,match='fingerprint'):
        BlockQueryStore(path,dict(target='half',updates=256))


def test_shared_opening_bank_preserves_queries_and_avoids_opening_replay():
    s=small_search();T=5;draws=torch.tensor([1,3,5])
    bank=OpeningBank.build(s,T,draws)
    for seat,hid in ((1,0),(0,7)):
        plain=BlockPopulation(s,seat,T,particles=3)
        original=plain.draw_bank
        plain.draw_bank=lambda h:draws if h==0 else original(h)
        cached=BlockPopulation(s,seat,T,particles=3,opening_bank=bank)
        a,b=BlockD1(plain),BlockD1(cached)
        np.testing.assert_array_equal(a.choices([hid]),b.choices([hid]))
        np.testing.assert_allclose(a.q[hid],b.q[hid],atol=3e-7)
        assert cached.observations<plain.observations


def test_independent_whole_block_scorer_terminates_both_seats():
    from scripts.pbs_block_d1_eval import trajectory
    s=small_search();T=5;draws=torch.tensor([1,3,5,2,4])
    full=OpeningBank.build(s,T,draws)
    model=OpeningBank(full.mean,full.sampled[:3],full.belief[:3],draws[:3],T)
    for seat in (0,1):
        attacker=BlockD1(BlockPopulation(s,seat,T,3,opening_bank=model))
        events=[]
        r=trajectory(s,attacker,seat,full.sampled[3+seat],full.belief[3+seat],16300+seat,log=lambda **kw:events.append(kw))
        assert 0<=r['score']<=1 and r['plies']<=9
        assert [e['latest_claim'] for e in events]==sorted(e['latest_claim'] for e in events)


def test_whole_block_scorer_resolves_zero_degree_frontier_after_four_raises():
    from types import SimpleNamespace
    from scripts.pbs_block_d1_eval import trajectory
    s=small_search();tree=s.tree(-1,0)
    p=torch.zeros(tree.e,len(s.d))
    for node in range(tree.n):
        off=int(tree.offsets[node]);degree=int(tree.degrees[node])
        if degree:
            columns=tree.column[off:off+degree]
            raises=(columns>0).nonzero().flatten()
            p[off+int(raises[0] if len(raises) else 0)]=1
    population=SimpleNamespace(updates=5,reaches={},query=lambda hs:None)
    class RaiseAttacker:
        def __init__(self):self.population=population
        def choices(self,hs):
            for h in hs:population.reaches[h]=np.ones(len(s.d))
            return np.array([[h.bit_length()+1]*len(s.d) for h in hs])
    result=trajectory(s,RaiseAttacker(),0,p,p,16399)
    assert result['new_solves']>=1
    assert 0<=result['score']<=1


def test_scorer_reuses_disk_decisions_without_assuming_loaded_moments(tmp_path):
    from scripts.pbs_block_d1_eval import trajectory
    s=small_search();T=5;draws=torch.tensor([1,3,5,2,4])
    full=OpeningBank.build(s,T,draws)
    model=OpeningBank(full.mean,full.sampled[:3],full.belief[:3],draws[:3],T)
    for seat in (0,1):
        scores=[]
        for repeat in range(2):
            store=BlockQueryStore(tmp_path/f'seat{seat}.sqlite',dict(seat=seat))
            attacker=BlockD1(BlockPopulation(s,seat,T,3,opening_bank=model,store=store))
            scores.append(trajectory(s,attacker,seat,full.sampled[3+seat],full.belief[3+seat],16300+seat)['score'])
            store.close()
        assert scores[0]==scores[1]
