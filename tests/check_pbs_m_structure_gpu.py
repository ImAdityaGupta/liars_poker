"""Finite correctness checks; run on the research VM, never CPU fallback."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_m_structure import StructuredM
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_range_m_engine import RangeChoiceEngine
from scripts.pbs_large_tree import LargeTree


@torch.no_grad()
def run():
    d,t,c=setup();torch.manual_seed(261115)
    base=(1-2*t.permute(2,0,1))*.4
    net=StructuredM(d,t,c,base,'ranges').to(d.device)
    x=torch.rand(8,len(d),device=d.device);y=torch.rand_like(x)
    x=x/x.sum(1,keepdim=True);y=y/y.sum(1,keepdim=True)
    last=torch.arange(8,device=d.device)+40;actor=torch.arange(8,device=d.device)%2
    pred=net.predict(last,x,y,actor)
    torch.testing.assert_close(pred,net.predict(last,x*.03,y*7,actor),atol=2e-6,rtol=2e-5)
    w=torch.cat((x*(y@d.T),y*(x@d)),1)
    zero=(pred*w).sum(1)/w.sum(1)
    assert float(zero.abs().max())<2e-6
    assert float(pred.abs().max())<=1.00001
    swapped=net.predict(last,y,x,1-actor)
    torch.testing.assert_close(pred,torch.cat(swapped.chunk(2,1)[::-1],1),atol=2e-6,rtol=2e-5)
    # Identical experts must reproduce the static solver, regardless of gates.
    static=ChoiceMatrixValue(d,t);static.correction.copy_(base-static.call_utility);static.prepare()
    # Compare identical stored float32 payoffs, not base versus the subtly
    # rounded reconstruction CALL + (base - CALL) near indifferent actions.
    actual=(static.call_utility+static.correction).clamp(-1,1)
    net.experts.copy_(actual[:,None].expand_as(net.experts));net.prepare()
    checks=[]
    for seat in (0,1):
        tree=LargeTree(t.shape[-1],60,seat,d.device,2,[])
        a=LargeChoiceEngine(tree,d,t,2,net=static,graph=False)
        b=RangeChoiceEngine(tree,d,t,2,net=net,graph=False)
        a.compile(x[:2],y[:2]);b.compile(x[:2],y[:2])
        for _ in range(16):a.advance(1);b.advance(1)
        for p,q in zip(a.average(),b.average()):
            torch.testing.assert_close(p,q,atol=3e-5,rtol=3e-4)
        ra=a.reaches(a.average(),x[:2],y[:2]);rb=b.reaches(b.average(),x[:2],y[:2])
        for s in (0,1):
            torch.testing.assert_close(a.leaves(ra,s),b.leaves(rb,s),atol=3e-7,rtol=3e-4)
        a.close();b.close();checks.append('identical experts seat '+str(seat))
    # Eager/graph parity with nonidentical experts, changing gates/ranges.
    net.experts[:,0].add_(.15).clamp_(-1,1);net.experts[:,1].sub_(.15).clamp_(-1,1)
    net.gate_own.normal_(0,2);net.gate_other.normal_(0,2);net.prepare()
    tree=LargeTree(t.shape[-1],60,0,d.device,2,[])
    a=RangeChoiceEngine(tree,d,t,2,net=net,graph=False)
    b=RangeChoiceEngine(tree,d,t,2,net=net,graph=True)
    a.compile(x[:2],y[:2]);b.compile(x[:2],y[:2]);a.advance(32);b.advance(32)
    for p,q in zip(a.average(),b.average()):torch.testing.assert_close(p,q,atol=2e-5,rtol=2e-4)
    # Independently materialize effective matrices for an inspection leaf.
    reach=a.reaches(a.average(),x[:2],y[:2]);got=a.leaves(reach,0)
    got1=a.leaves(reach,1);cp=a.choice_average();count=len(tree.boundary)
    for j,node in enumerate(tree.boundary.tolist()):
        cl=int(tree.lasts[node]);own,other=reach[0][:,node],reach[1][:,node]
        g=net.gate(cl,own,other)[:,None,None]
        m=g*net.weighted_experts[cl,0]+(1-g)*net.weighted_experts[cl,1]
        call=net.call_utility[cl]*d;pp=cp[torch.arange(2,device=d.device)*count+j]
        qc=other@call.T;qm=torch.bmm(m,other[:,:,None]).squeeze(-1)
        expected=qc*pp[:,0]+qm*pp[:,1]
        other_expected=-(own*pp[:,0])@call-torch.bmm((own*pp[:,1])[:,None],m).squeeze(1)
        torch.testing.assert_close(got[:,j],expected,atol=2e-7,rtol=2e-5)
        torch.testing.assert_close(got1[:,j],other_expected,atol=2e-7,rtol=2e-5)
    # Exercise export, committed play, gadget handoff and the actual attacker
    # end-to-end in a deliberately short eight-claim integration fixture.
    a.close();b.close()
    from scripts.pbs_large_choice_export import export_large_engine
    from scripts.pbs_sog_committed import CommittedPolicy,save_plan,load_plan
    from scripts.pbs_range_m_engine import RangeChoiceSearch
    from scripts.pbs_minraise_d1 import MinRaiseD1
    from scripts.pbs_sog_evaluation import play
    import numpy as np
    short=t[:,:,:8].contiguous()
    toy=StructuredM(d,short,c,base[:8],'ranges').to(d.device);toy.prepare()
    tree=LargeTree(8,-1,0,d.device,2,[])
    engine=RangeChoiceEngine(tree,d,short,net=toy,graph=True)
    uniform=d.new_full((1,len(d)),1/len(d));engine.compile(uniform,uniform);engine.advance(32)
    plan=export_large_engine(engine,0,dict(test=True,updates=32))
    folder=Path('artifacts/pbs_sog_learning_lab_20261121/m_structure_20261126/export_smoke')
    ident=dict(test='range M eight-claim integration fixture',version=1)
    save_plan(folder,plan,ident);plan=load_plan(folder,ident)
    search=RangeChoiceSearch(d,short,toy,updates=32,passes=1,extra_edges=32,
        terminal_cutoff=0,selection_updates=4)
    played=[]
    for seat in (0,1):
        policy=CommittedPolicy(search,seat,plan.block(seat),max_blocks=32)
        attacker=MinRaiseD1(policy,2);players=[attacker,attacker];players[seat]=policy
        result=play(d,short,players,np.random.default_rng(2711+seat),tracked=seat)
        assert 0<=result['score']<=1.000001 and np.isfinite(result['controlled'])
        played.append(dict(seat=seat,solves=policy.solves,score=result['score'],actions=result['actions']))
    assert sum(r['solves'] for r in played)>0,'Fixture failed to exercise a handoff'
    return dict(passed=True,checks=checks+['zero sum','range scaling','seat swap',
        'eager/graph','independent dense contraction','lossless export/reload',
        'committed play and gadget handoff against N2 attacker'],
        integration_games=played,max_zero_sum_error=float(zero.abs().max()))


if __name__=='__main__':print(json.dumps(run()))
