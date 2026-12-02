"""Small exact numerical gates for the passive averaging recorder."""
import argparse
import json
from types import SimpleNamespace
import torch
from scripts.pbs_online_average import SparseFloatCodec,OnlineAverage
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def main(a):
    torch.manual_seed(301130);torch.set_num_threads(8)
    codec=SparseFloatCodec(chunk=4096,max_gib=1)
    for n in (1,31,32,255,256,257,4001,4096):
        z=torch.randn(n,device='cuda');z[torch.rand_like(z)<.94]=0
        if n>32:z[:4]=torch.tensor([1e-35,1e30,-1e-30,-1e20],device='cuda')
        frame=codec.save(z);back=codec.load(frame,n).clone()
        assert torch.equal(z,back),(n,(z-back).abs().max())
        z.add_(torch.rand_like(z));frame=codec.save(z,frame)
        assert torch.equal(z,codec.load(frame,n))
        frame=codec.save(torch.zeros_like(z),frame);assert frame is None
    print(json.dumps(dict(stage='codec_exact_roundtrip_passed')),flush=True)
    h,k=13,10;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    n,l,edges=uniform_counts(k-2)
    plan=dict(second=1,batch=2,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],h,averages=True);e=StreamEngine(arena,d,t,net,1,2);e.compile_halves()
    priors=[d.new_full((1,h),1/h) for _ in (0,1)]
    prefix=[torch.rand(2,h,device='cuda') for _ in (0,1)]
    prefix[0][0,:3]=0;prefix[1][1]=0
    roots=[p*q for p,q in zip(prefix,priors)]
    avg=OnlineAverage(5,chunk=4096,max_gib=1)
    for it in range(5):
        for seat in (0,1):e.run_half(seat,roots,prefix,it)
    for z in [*e.sums,e.choice_sum,e.response_sum]:z.zero_()
    maxerr=0.
    for it in range(5,13):
        avg.record(0,e,prefix,priors,it)
        for seat in (0,1):
            e.counter.fill_(it);e.average_counter.fill_(it-5)
            for dst,src in zip(e.base,roots):dst.copy_(src)
            for dst,src in zip(e.prefix,prefix):dst.copy_(src)
            e.graphs[seat].replay()
        avg.finish(it+1)
        for name,z in [('reg0',e.sums[0]),('reg1',e.sums[1]),('choice',e.choice_sum),('response',e.response_sum)]:
            out=torch.empty_like(z);avg.read_array(0,name,out)
            err=float((out-z).abs().max());maxerr=max(maxerr,err)
            torch.testing.assert_close(out,z,rtol=3e-6,atol=2e-6)
    print(json.dumps(dict(stage='dense_average_parity_passed',max_absolute_error=maxerr,average_count=avg.count)),flush=True)
    integration()


@torch.no_grad()
def integration():
    from scripts.check_pbs_checkpoint_cycle import setup,expansions,state,compare
    from scripts.pbs_direct_checkpoint import DirectCheckpoint
    from scripts.pbs_six_common import OUT
    import time
    args=SimpleNamespace(full=False)
    def make():
        s=setup(args);s.grow(expansions(s,args));return s
    def regret_state(s):
        result=state(s,False)
        result['top'].pop('sums');result['top'].pop('value_sum');result.pop('early')
        result.pop('online_average',None)
        return result
    def averages(s):
        out={}
        for key,shapes in s.online_average.shapes.items():
            for name,shape in shapes.items():
                z=torch.empty(shape,device='cuda');s.online_average.read_array(key,name,z)
                out[key,name]=z.cpu()
        return out
    s=make();s.advance(5);s.start_online_average(chunk=4096,max_gib=1);s.advance(2)
    source=regret_state(s)
    # The observer must not change a single float of the regret trajectory.
    baseline=make();baseline.advance(7)
    err=compare(regret_state(baseline),source);assert err==0
    print(json.dumps(dict(stage='regret_trajectory_unchanged',max_error=err)),flush=True)
    folder=OUT/f'online_average_small_gate_{time.time_ns()}'
    saver=DirectCheckpoint(folder,identity={'test':'online_average_v1'})
    s.checkpoint_growth=[dict(iteration=0,expansions=expansions(s,args))]
    folder.mkdir(parents=True,exist_ok=True)
    env=folder/'source_environment.pt'
    torch.save(dict(d=s.d.cpu(),truth=s.truth.cpu(),experts=s.net.experts.detach().cpu()),env)
    s.frozen_environment=env
    saver.start(s,asynchronous=False)
    policy_reader(s,saver.latest()[0])
    s.advance(1);expected=state(s,False);expected_average=averages(s)
    restored=setup(args);saver.restore(restored)
    assert restored.iteration==7 and restored.online_average.start==5 and restored.online_average.count==2
    restored.advance(1)
    err=compare(state(restored,False),expected)
    err=max(err,compare(averages(restored),expected_average));assert err==0
    print(json.dumps(dict(stage='checkpoint_next_update_exact',max_error=err,average_start=5,average_count=3)),flush=True)


@torch.no_grad()
def policy_reader(s,folder):
    from scripts.pbs_checkpoint_policy import CheckpointOpening
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_partition_reference import HalfPassEngine
    from scripts.pbs_combinatorial_tree import CombinatorialTree
    from scripts.pbs_paged_policy import claims
    opening=CheckpointOpening(folder,s.d,s.truth,s.net)
    portable=CheckpointOpening.load(folder)
    torch.testing.assert_close(portable.rows(0),opening.rows(0))
    from scripts.pbs_checkpoint_policy import freeze
    receipt=freeze(folder,folder.parent/'played_policy')
    frozen=CheckpointOpening.load(receipt['path'])
    for history in (0,1,3,7,15,31,63):
        if opening.covers(history):torch.testing.assert_close(frozen.rows(history),opening.rows(history),rtol=0,atol=0)
    # Compare independent analytic reader rows with every stored parent row.
    count=0
    for pi,plan in enumerate(s.plans):
        tree=CombinatorialTree(s.truth.shape[-1],plan['second'],0,'cpu',4)
        sums=[]
        for seat in (0,1):
            z=torch.empty(s.online_average.shapes[pi][f'reg{seat}'],device='cuda')
            s.online_average.read_array(pi,f'reg{seat}',z);sums.append(z.cpu())
        for bi,prefix in enumerate(plan['histories']):
            for node in range(tree.n):
                degree=int(tree.degrees[node])
                if not degree:continue
                history=prefix|(int(tree.masks[node])<<(plan['second']+1));seat=int(tree.actors[node])
                start=int(tree.local[int(tree.offsets[node])]);z=sums[seat][bi,start:start+degree]
                mass=z.sum(0);expected=torch.where(mass[None]>0,z/mass.clamp_min(torch.finfo(torch.float32).tiny),1/degree)
                columns=tree.column[int(tree.offsets[node]):int(tree.offsets[node])+degree].long()
                actual=opening.rows(history)[:,columns].T
                torch.testing.assert_close(actual,expected,rtol=1e-6,atol=1e-7);count+=1
    # Independent full-tree frozen-policy backup checks handoff bounds,
    # including selected two-ply children and both protected seats.
    extensions=[int(x['history']) for x in s.overlay.expansions]
    tree=LargeTree(s.truth.shape[-1],-1,0,'cuda',6,extensions)
    e=HalfPassEngine(tree,s.d,s.truth,net=s.net,graph=False);e.compile(*s.roots)
    for seat in (0,1):
        for local,edge in enumerate(tree.seat_edges[seat].cpu().tolist()):
            history=int(tree.masks[int(tree.parent[edge])]);action=int(tree.column[edge])
            e.sums[seat][0,local]=opening.rows(history)[:,action].to('cuda')
    for leaf,node in enumerate(tree.boundary.cpu().tolist()):
        history=int(tree.masks[node]);e.choice_sum[leaf]=opening.latent(history,'choice').to('cuda')
        e.response_sum[leaf]=opening.latent(history,'response').to('cuda')
    e.updating=False;p=e.average();reach=e.reaches(p,*s.roots);error=0.;anchors=0
    for protected in (0,1):
        checked=0
        initial=e._workspace()[2]
        e.leaves(reach,1-protected,initial_values=initial,best_response=True)
        br,_=e.backup(p,reach,1-protected,None,best_response=True,initial_values=initial,return_q=False)
        for node,history in enumerate(tree.masks):
            ply=int(history).bit_count()
            if ply not in (5+protected,7+protected) or int(history).bit_length()==tree.k:continue
            # P1 anchor must precede a handoff, not an extended branch that
            # necessarily remains entirely within the committed block.
            if checked>=40:break
            actual=opening.summary(int(history),protected,'cuda').opponent_value
            mass=reach[protected][:,node]@(s.d if protected==0 else s.d.T)
            expected=br[:,node]/mass.clamp_min(1e-30)
            err=float((actual-expected).abs().max());error=max(error,err)
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-5);anchors+=1;checked+=1
    print(json.dumps(dict(stage='direct_policy_reader_passed',rows=count,bound_anchors=anchors,max_bound_error=error,
                          read_mib=opening.read_bytes/2**20,replayed_updates=0)),flush=True)


if __name__=='__main__':main(argparse.ArgumentParser().parse_args())
