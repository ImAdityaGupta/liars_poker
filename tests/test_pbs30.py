import numpy as np
import torch
from scripts.pbs30_runtime import game30,new_model,Search
from scripts.pbs18_core import game18,Tree
from scripts.pbs18_hidden import realization_contribution
from scripts.pbs30_evaluation import Population,D1,evaluate


def test_game_and_features():
    d,t,c=game30();assert d.shape==(35,35) and t.shape==(35,35,30)
    torch.testing.assert_close(d,d.T);torch.testing.assert_close(t,t.transpose(0,1))
    assert abs(float(d.sum())-1)<1e-6


def test_sampler_rejects_incompatible_hand_support():
    import pytest
    from scripts.pbs18_block_learning import advance_block as legacy_advance
    from scripts.pbs30_sampling import advance_block
    d,t,c=game30();tree=Tree(d,t,10,0,depth=2)
    hand=int((c[:,0]==3).nonzero()[0]);x=torch.zeros(2,35);x[:,hand]=1
    assert d[hand,hand]==0  # Six cards of one rank cannot be dealt.
    with pytest.raises(RuntimeError,match='invalid multinomial'):
        legacy_advance(tree,tree.uniform.expand(2,-1,-1),x,x,exploration=0)
    result=advance_block(tree,tree.uniform.expand(2,-1,-1),x,x,exploration=0)
    assert result['impossible_joint']==2 and len(result['last'])==0


def test_joint_support_requirement_changes_between_specs():
    d18,_,_=game18();d30,_,_=game30()
    assert bool((d18>0).all())  # Any two 2-card rank hands fit four suits.
    assert bool((d30==0).any())  # Two 3-card hands can require five or six copies.


def test_sampler_does_not_hide_invalid_policy():
    import pytest
    from scripts.pbs30_sampling import advance_block
    d,t,c=game30();tree=Tree(d,t,10,0,depth=2);x=torch.full((1,35),1/35)
    with pytest.raises(RuntimeError,match='compatible PBS'):
        advance_block(tree,torch.zeros_like(tree.uniform),x,x,exploration=0)


def test_lazy_population_matches_explicit_reach_mixture():
    torch.set_num_threads(1);d,t,c=game18();t=t[:,:,:4];net=new_model(d,t,c,width=16)
    search=Search(d,t,net,graph=False);full=Tree(d,t,-1,0);root=d.new_full((1,10),.1)
    for seat in (0,1):
        pop=Population(search,seat,updates=4,particles=3)
        pop.ensure(list(range(16)))
        policies=full.uniform.expand(3,-1,-1).clone()
        for node,hid in enumerate(full.masks):
            p,cols=pop.node_policy(hid);off=int(full.offsets[node]);degree=int(full.degrees[node])
            policies[:,off:off+degree]=p
        mixed=full.normalize_strategy(realization_contribution(full,policies).sum(0,keepdim=True))
        for node,hid in enumerate(full.masks):
            if hid.bit_count()%2!=seat:continue
            off=int(full.offsets[node]);degree=int(full.degrees[node]);cols=full.column[off:off+degree]
            torch.testing.assert_close(torch.from_numpy(pop.probs[hid][:,cols.numpy()]).float(),mixed[0,off:off+degree].T,atol=2e-6,rtol=2e-5)
        # Independently enumerate the D1 raise/call leaf calculation.
        attacker=D1(pop);histories=[h for h in range(16) if h.bit_count()%2!=seat]
        chosen=attacker.choices(histories)
        for index,hid in enumerate(histories):
            last=hid.bit_length()-1;reach=pop.states[hid][2].mean(0).numpy()
            for hand in range(10):
                mass=d[hand].numpy()*reach
                if mass.sum()==0:continue
                mass/=mass.sum();values=[];actions=[]
                if last>=0:actions.append(0);values.append(sum(mass[y]*(1-float(t[hand,y,last])) for y in range(10)))
                for a in range(last+1,4):
                    prob=pop.probs[hid|1<<a];v=0.
                    for y in range(10):
                        v+=mass[y]*prob[y,0]*float(t[hand,y,a])
                        for b in range(a+1,4):v+=mass[y]*prob[y,b+1]*(1-float(t[hand,y,b]))
                    actions.append(a+1);values.append(v)
                best=max(values)
                assert values[actions.index(int(chosen[index,hand]))]>=best-1e-6


def test_fresh_game_evaluation_completes():
    torch.set_num_threads(1);d,t,c=game18();t=t[:,:,:4];net=new_model(d,t,c,width=16)
    result=evaluate(Search(d,t,net,graph=False),4,3,32,120,lambda **kw:None,batch=16)
    assert all(s['games']==32 for s in result['seats'])
    assert np.isfinite(result['gap_percent'])


def test_persistent_adam_resume_keeps_matching_moments(tmp_path):
    from scripts.pbs30_training import fit
    torch.set_num_threads(1);torch.manual_seed(321);d,t,c=game18();net=new_model(d,t,c,width=16)
    n=64;x=torch.rand(n,10);x/=x.sum(1,keepdim=True);y=torch.rand(n,10);y/=y.sum(1,keepdim=True)
    data=dict(last=torch.arange(n)%17,actor=torch.arange(n)%2,x=x,y=y,
              v0=torch.ones(n,10)*.2,v1=torch.ones(n,10)*-.2,count=torch.ones(n))
    optimizer=torch.optim.Adam(net.parameters(),lr=.001)
    first=fit(net,optimizer,[data],16,32,.001,lambda **kw:None)
    assert first['optimizer_step']>0
    path=tmp_path/'resume.pt';torch.save(dict(model=net.state_dict(),optimizer=optimizer.state_dict()),path)
    restored=new_model(d,t,c,width=16);other=torch.optim.Adam(restored.parameters(),lr=.001)
    state=torch.load(path,weights_only=True);restored.load_state_dict(state['model']);other.load_state_dict(state['optimizer'])
    torch.manual_seed(98);fit(net,optimizer,[data],8,32,.001,lambda **kw:None)
    torch.manual_seed(98);fit(restored,other,[data],8,32,.001,lambda **kw:None)
    for a,b in zip(net.parameters(),restored.parameters()):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_reused_target_backup_matches_reference_on_cpu():
    from scripts.pbs30_runtime import Engine
    torch.set_num_threads(1);torch.manual_seed(725);d,t,c=game18();net=new_model(d,t,c,width=16)
    torch.nn.init.normal_(net.trunk[-1].weight,std=.01)
    tree=Tree(d,t,10,0,depth=2);x=torch.rand(2,10);x/=x.sum(1,keepdim=True);y=x.flip(1)
    draw=torch.tensor([2,8])
    with torch.no_grad():
        base=tree.solve(x,y,updates=8,model=net,graph=False,sample_iterations=draw,return_iterate_values=True,evaluate_result=False)
        got=Engine(tree,net,2,True,False).run(x,y,8,draw)
    torch.testing.assert_close(got['sampled_policy'],base['sampled_policy'],atol=0,rtol=0)
    for s in (0,1):torch.testing.assert_close(got['values'][s],base['values'][s],atol=0,rtol=0)


def test_duplicate_belief_reuse_preserves_sampled_iterates_and_targets():
    torch.set_num_threads(1);torch.manual_seed(726);d,t,c=game18();net=new_model(d,t,c,width=16)
    torch.nn.init.normal_(net.trunk[-1].weight,std=.01)
    x=torch.rand(2,10);x/=x.sum(1,keepdim=True);y=x.flip(1)
    x=x.repeat(8,1);y=y.repeat(8,1);draw=torch.arange(16)%8+1
    search=Search(d,t,net,graph=False)
    a=search.solve(10,0,x,y,8,draw,dedup=False);b=search.solve(10,0,x,y,8,draw,dedup=True)
    torch.testing.assert_close(a['sampled_policy'],b['sampled_policy'],atol=1e-5,rtol=1e-5)
    for s in (0,1):torch.testing.assert_close(a['values'][s],b['values'][s],atol=1e-6,rtol=1e-5)
    assert search.deduplicated_rows==14


def test_dead_particle_pruning_preserves_mixed_policy_and_d1():
    torch.set_num_threads(1);torch.manual_seed(316);d,t,c=game18();t=t[:,:,:4];net=new_model(d,t,c,width=16)
    histories=list(range(16))
    for seat in (0,1):
        a=Population(Search(d,t,net,graph=False),seat,8,16,prune_dead=False)
        b=Population(Search(d,t,net,graph=False),seat,8,16,prune_dead=True)
        # Represent particles already ruled out by earlier defender play.
        a.states[0][2][:8]=0;b.states[0][2][:8]=0
        a.ensure(histories);b.ensure(histories)
        for h in histories:np.testing.assert_allclose(a.probs[h],b.probs[h],atol=2e-6,rtol=2e-5)
        np.testing.assert_array_equal(D1(a).choices(histories),D1(b).choices(histories))
    assert b.skipped_particles>0


def test_batched_evaluator_matches_exact_uniform_vs_call_values():
    from scripts.pbs30_batched_eval import evaluate_batched
    torch.set_num_threads(1);d,t,c=game18();t=t[:,:,:4];net=new_model(d,t,c,width=16)
    class UniformSearch(Search):
        def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
            p=self.tree(last,actor).uniform
            return dict(sampled_policy=p.expand(len(x),-1,-1).clone(),
                        trace=p.expand(updates*len(x),-1,-1).clone() if trace else None)
    result=evaluate_batched(UniformSearch(d,t,net,graph=False),4,3,4096,120,lambda **kw:None,batch=256,opponent='call')
    expected0=float((d[:,:,None]*t).sum((0,1)).mean())
    expected1=float(((d*(1-t[:,:,0])).sum()+(d[:,:,None]*t[:,:,1:]).sum())/4)
    for seat,p in enumerate((expected0,expected1)):
        assert result['seats'][seat]['games']==4096
        assert abs(result['seats'][seat]['win_percent']/100-p)<.03


def test_batched_evaluator_actual_search_and_d1_complete():
    from scripts.pbs30_batched_eval import evaluate_batched
    torch.set_num_threads(1);d,t,c=game18();t=t[:,:,:4];net=new_model(d,t,c,width=16)
    result=evaluate_batched(Search(d,t,net,graph=False),4,4,64,120,lambda **kw:None,batch=32)
    assert all(s['games']==64 for s in result['seats'])
    assert np.isfinite(result['gap_percent'])


def test_forced_call_search_is_exact_for_both_actors():
    from scripts.pbs30_batched_eval import EvaluationSearch
    torch.set_num_threads(1);d,t,c=game18();net=new_model(d,t,c,width=16)
    x=torch.rand(3,10);x/=x.sum(1,keepdim=True);y=x.flip(1)
    for actor in (0,1):
        a=Search(d,t,net,graph=False).solve(17,actor,x,y,16,trace=True)
        b=EvaluationSearch(d,t,net,graph=False).solve(17,actor,x,y,16,trace=True)
        torch.testing.assert_close(a['sampled_policy'],b['sampled_policy'],atol=0,rtol=0)
        torch.testing.assert_close(a['trace'],b['trace'],atol=0,rtol=0)
        for s in (0,1):torch.testing.assert_close(a['values'][s],b['values'][s],atol=2e-7,rtol=1e-6)
