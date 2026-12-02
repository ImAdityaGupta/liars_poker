"""Compare a streamed six-plus-selected-two tree with a monolithic tree."""
import argparse
from pathlib import Path
import tempfile
import shutil
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_stream_engine import partition_batches
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameEngine,ContinuationGameBank


@torch.no_grad()
def main(grow=False,replay=False):
    torch.set_num_threads(1);torch.manual_seed(291129);torch.set_float32_matmul_precision('highest')
    k,h=11,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.3;y=torch.rand_like(x)*.1;x[0,0]=0;y[0,1]=0
    plans=partition_batches(k,100,3);items=[];extensions=[]
    for pi,plan in enumerate(plans[:3]):
        tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
        if not len(tree.boundary):continue
        for bi in range(plan['batch']):
            for leaf in sorted(set([0,len(tree.boundary)//2])):
                node=int(tree.boundary[leaf]);history=plan['histories'][bi]|(tree.masks[node]<<(plan['second']+1))
                item=dict(plan=pi,batch=bi,leaf=leaf,last=int(tree.lasts[node]),history=str(history))
                items.append(item);extensions.append(history)
    initial=[] if grow else extensions
    full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,initial),d,t,net=net,graph=False);full.compile(x,y)
    writer=None
    if replay:
        from scripts.pbs_upper_trace import UpperTrace
        folder=Path(tempfile.mkdtemp(prefix='growth_replay_',dir=OUT));writer=UpperTrace(folder,dict(test='growth'),create=True)
    stream=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,expansions=[] if grow else items,trace_writer=writer)
    start_iteration=0
    if grow:
        used=[]
        for new_items in (items[:len(items)//2],items[len(items)//2:]):
            full.advance(8);stream.advance(8);start_iteration+=8
            used.extend(int(v['history']) for v in new_items)
            old=full
            full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,used),d,t,net=net,graph=False);full.compile(x,y)
            for seat in (0,1):
                source={(old.tree.masks[int(old.tree.parent[edge])],int(old.tree.column[edge])):j
                        for j,edge in enumerate(old.tree.seat_edges[seat].cpu().tolist())}
                for j,edge in enumerate(full.tree.seat_edges[seat].cpu().tolist()):
                    key=(full.tree.masks[int(full.tree.parent[edge])],int(full.tree.column[edge]))
                    if key in source:full.reg[seat][:,j]=old.reg[seat][:,source[key]]
                full.normalize(full.reg[seat],seat,out=full.p[seat])
            old_leaves={old.tree.masks[node]:j for j,node in enumerate(old.tree.boundary.cpu().tolist())}
            for j,node in enumerate(full.tree.boundary.cpu().tolist()):
                key=full.tree.masks[node]
                if key in old_leaves:
                    for name in ('choice_reg','response_reg'):getattr(full,name)[j]=getattr(old,name)[old_leaves[key]]
            old.close();del old
            stream.grow(new_items)
    assert full.tree.e==stream.top.tree.e+sum(p['batch']*sum(p['edges']) for p in plans)+stream.overlay.added_edges
    edge_maps=[{(full.tree.masks[int(full.tree.parent[e])],int(full.tree.column[e])):i
                for i,e in enumerate(full.tree.seat_edges[s].cpu().tolist())} for s in (0,1)]
    leaf_map={full.tree.masks[n]:i for i,n in enumerate(full.tree.boundary.cpu().tolist())}
    results=[]
    def check(e,batch,history,averages=False):
        masks=[history|(m<<(e.tree.last+1)) for m in e.tree.masks]
        error=0.
        for seat in (0,1):
            ids=[edge_maps[seat][(masks[int(e.tree.parent[edge])],int(e.tree.column[edge]))]
                 for edge in e.tree.seat_edges[seat].cpu().tolist()]
            expected=full.reg[seat][:,ids];actual=e.reg[seat][batch:batch+1]
            if actual.numel():error=max(error,float((expected-actual).abs().max()))
            torch.testing.assert_close(expected,actual,atol=2e-6,rtol=2e-4)
            if averages:
                expected=full.normalize(full.sums[seat],seat)[:,ids]
                actual=e.normalize(e.sums[seat],seat)[batch:batch+1]
                torch.testing.assert_close(expected,actual,atol=2e-4,rtol=2e-4)
        keep=[i for i,n in enumerate(e.tree.boundary.cpu().tolist()) if masks[n] in leaf_map]
        if keep:
            ids=[leaf_map[masks[int(e.tree.boundary[i])]] for i in keep]
            for name in ('choice_reg','response_reg'):
                actual=getattr(e,name).view(e.batch,len(e.tree.boundary),-1,h)[batch,keep]
                expected=getattr(full,name)[ids]
                error=max(error,float((expected-actual).abs().max()))
                torch.testing.assert_close(expected,actual,atol=2e-6,rtol=2e-4)
            if averages:
                for name in ('choice_sum','response_sum'):
                    actual=getattr(e,name).view(e.batch,len(e.tree.boundary),-1,h)[batch,keep]
                    expected=getattr(full,name)[ids]
                    torch.testing.assert_close(e.probabilities(actual),full.probabilities(expected),atol=2e-4,rtol=2e-4)
        return error
    for target in (1,8,32):
        full.advance(target-int(full.counter));stream.advance(target+start_iteration-stream.iteration)
        error=check(stream.top,0,0)
        for pi,plan in enumerate(plans):
            e=stream.load_part(pi)
            for bi,history in enumerate(plan['histories']):error=max(error,check(e,bi,history))
            for group in stream.overlay.groups[pi]:
                child=stream.overlay.load_child(group)
                for bi,slot in enumerate(group['slots'].cpu().tolist()):
                    history=int(stream.overlay.parent_items[pi][slot]['history'])
                    error=max(error,check(child,bi,history))
        row=dict(updates=target,max_state_error=error,edges=full.tree.e,added_edges=stream.overlay.added_edges)
        results.append(row);event(stage='overlay_parity',**row)
    atomic(OUT/('growth_parity.json' if grow else 'overlay_parity.json'),dict(passed=True,rows=results))
    if replay:
        from scripts.pbs_upper_trace import prefix_indices
        from scripts.pbs_partition_replay import PartitionReplay
        dense=writer.dense();indices=prefix_indices(stream.top,stream.plans)
        for pi,(plan,(first,response)) in enumerate(zip(stream.plans,indices)):
            traces=[torch.from_numpy(z.copy()) for z in (dense[0][:,first],dense[2][:,first],dense[1][:,response])]
            r=PartitionReplay(d,t,net,plan,pi,traces,[x,y],growth=writer.manifest.get('growth',[]),
                              counters=writer.counters(),average_start=start_iteration).advance()
            for bi,history in enumerate(plan['histories']):check(r.parent,bi,history,averages=True)
            if r.overlay:
                for group in r.overlay.groups[pi]:
                    child=r.overlay.load_child(group);r.overlay.average_store.load(group['key'],child)
                    for bi,slot in enumerate(group['slots'].cpu().tolist()):
                        history=int(r.overlay.parent_items[pi][slot]['history'])
                        check(child,bi,history,averages=True)
            del r
        atomic(OUT/'growth_replay_parity.json',dict(passed=True,updates=stream.iteration))
        from scripts.pbs_stream_recovery import recover
        resumed=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,lazy_arena=True)
        recover(resumed,writer)
        full.advance(1);resumed.advance(1)
        check(resumed.top,0,0,averages=True)
        for pi,plan in enumerate(plans):
            e=resumed.load_part(pi)
            for bi,history in enumerate(plan['histories']):check(e,bi,history)
            for group in resumed.overlay.groups[pi]:
                child=resumed.overlay.load_child(group)
                for bi,slot in enumerate(group['slots'].cpu().tolist()):
                    check(child,bi,int(resumed.overlay.parent_items[pi][slot]['history']))
        event(stage='growth_replay_passed',updates=resumed.iteration)
        atomic(OUT/'growth_recovery_parity.json',dict(passed=True,updates=resumed.iteration))
        shutil.rmtree(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--grow',action='store_true');parser.add_argument('--replay',action='store_true')
    args=parser.parse_args();main(args.grow or args.replay,args.replay)
