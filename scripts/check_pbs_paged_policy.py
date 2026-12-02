"""Verify analytical row indexing, bounded page IO and played handoffs."""
from pathlib import Path
import shutil
import tempfile
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_paged_policy import row_location,save_page,load_page,suffix_export,PagedOpening,rank
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine,export_game_engine
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_suffix_replay import SuffixReplay
from scripts.pbs_upper_trace import UpperTrace,prefix_indices
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_regularized_gadget import RegularizedBlock
import argparse


@torch.no_grad()
def main(growth=False,trace=False):
    torch.set_num_threads(1);torch.manual_seed(291129);torch.set_float32_matmul_precision('highest')
    for k,last,depth in [(10,-1,2),(10,1,4),(10,6,4),(69,1,4)]:
        tr=CombinatorialTree(k,last,0,'cpu',depth)
        nodes=list(range(tr.n)) if tr.n<2000 else list(range(20))+list(range(10000,tr.n,4999))
        for node in nodes:
            got=row_location(k,last,tr.masks[node],depth)
            if int(tr.degrees[node])==0:assert got is None;continue
            seat,start,columns=got;offset=int(tr.offsets[node]);degree=int(tr.degrees[node])
            assert seat==int(tr.actors[node]) and start==int(tr.local[offset])
            assert columns==tr.column[offset:offset+degree].tolist()
    k,h=9,5;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');y=torch.rand_like(x);x/=x.sum();y/=y.sum()
    folder=Path(tempfile.mkdtemp(prefix='paged_policy_',dir=OUT));writer=UpperTrace(folder/'trace',dict(test=True),create=True)
    stream=StreamingOpening(d,t,net,x,y,target_nodes=100,max_batch=3,trace_writer=writer,early_average=True)
    extensions=[];average_start=0
    if growth:
        stream.advance(8);items=[]
        for pi,part in enumerate(stream.plans[:2]):
            tree=CombinatorialTree(k,part['second'],0,'cpu',4)
            if not len(tree.boundary):continue
            node=int(tree.boundary[0]);history=part['histories'][0]|(tree.masks[node]<<(part['second']+1))
            items.append(dict(plan=pi,batch=0,leaf=0,last=int(tree.lasts[node]),history=str(history)))
            extensions.append(history)
        stream.grow(items);average_start=8
    stream.advance(32)
    dense=writer.dense();indices=prefix_indices(stream.top,stream.plans)
    manifest=dict(complete=False,claims=k,metrics={},root_own=[v.cpu().tolist() for v in (x,y)],pages={},children={})
    manifest['upper']=save_page(folder/'upper.page',dict(p=stream.top.average()))
    for index,(plan,(first,response)) in enumerate(zip(stream.plans,indices)):
        old,new,other=[torch.from_numpy(z.copy()) for z in (dense[0][:,first],dense[2][:,first],dense[1][:,response])]
        r=stream.top.reaches(stream.top.average(),x,y);ii=plan['positions']
        roots=[z[:,stream.top.tree.boundary[ii]].squeeze(0).clone() for z in r]
        if growth:
            from scripts.pbs_partition_replay import PartitionReplay
            from scripts.pbs_partition_export import export_partition
            e=PartitionReplay(d,t,net,plan,index,[old,new,other],[x,y],growth=writer.manifest['growth'],
                              counters=writer.counters(),average_start=average_start).advance()
            export=export_partition(e,roots,folder)
            p,bounds=export['p'],export['bounds'];manifest['children'].update(export['children'])
        else:
            e=SuffixReplay(d,t,net,plan['second'],old,new,other,[x,y]).replay()
            p,bounds=suffix_export(e,roots)
        for bi,history in enumerate(plan['histories']):
            data=dict(p=[v[bi:bi+1] for v in p],bounds=[v[bi:bi+1] for v in bounds])
            meta=save_page(folder/f'{history}.page',data);manifest['pages'][str(history)]=meta
            back=load_page(folder/meta['file'],meta['sha256'])
            for key in ('p','bounds'):
                for aa,bb in zip(data[key],back[key]):assert torch.equal(aa.cpu(),bb)
        del e,p,bounds
    manifest['complete']=True;atomic(folder/'policy.json',manifest);paged=PagedOpening(folder)
    if trace:
        from scripts.pbs_trace_policy import publish,TraceOpening
        publish(stream,writer,folder/'trace_policy',cache_gib=.01)
        traced=TraceOpening(folder/'trace_policy',progress=event)
    full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,[]),d,t,net=net,graph=False);full.compile(x,y)
    if growth:
        full.advance(8);old=full
        full=ContinuationGameEngine(LargeTree(k,-1,0,'cuda',6,extensions),d,t,net=net,graph=False);full.compile(x,y)
        for seat in (0,1):
            ids={(old.tree.masks[int(old.tree.parent[edge])],int(old.tree.column[edge])):j
                 for j,edge in enumerate(old.tree.seat_edges[seat].cpu().tolist())}
            for j,edge in enumerate(full.tree.seat_edges[seat].cpu().tolist()):
                key=(full.tree.masks[int(full.tree.parent[edge])],int(full.tree.column[edge]))
                if key in ids:full.reg[seat][:,j]=old.reg[seat][:,ids[key]]
            full.normalize(full.reg[seat],seat,out=full.p[seat])
        leaves={old.tree.masks[node]:j for j,node in enumerate(old.tree.boundary.cpu().tolist())}
        for j,node in enumerate(full.tree.boundary.cpu().tolist()):
            key=full.tree.masks[node]
            if key in leaves:
                for name in ('choice_reg','response_reg'):getattr(full,name)[j]=getattr(old,name)[leaves[key]]
        old.close();del old
    full.advance(32)
    plan=export_game_engine(full,0,{})
    worst=0.
    for history in plan.index:
        for seat in (0,1):
            block=paged.block(seat);reference=RegularizedBlock(plan,seat)
            assert block.covers(history)==reference.covers(history)
            if block.covers(history):
                aa,bb=block.rows(history),reference.rows(history)
                worst=max(worst,float((aa-bb).abs().max()))
                torch.testing.assert_close(aa,bb,atol=2e-4,rtol=2e-4)
                if trace:torch.testing.assert_close(traced.block(seat).rows(history),aa,atol=2e-4,rtol=2e-4)
            if history in plan.summary_index[seat]:
                aa,bb=block.summary(history,'cpu'),reference.summary(history,'cpu')
                for key in ('own','opponent_value','opponent_reference'):
                    torch.testing.assert_close(getattr(aa,key),getattr(bb,key),atol=2e-4,rtol=2e-4)
                    if trace:
                        cc=traced.block(seat).summary(history,'cpu')
                        torch.testing.assert_close(getattr(cc,key),getattr(aa,key),atol=2e-4,rtol=2e-4)
    event(stage='paged_policy_passed',max_policy_error=worst,pages=len(manifest['pages']))
    atomic(OUT/('paged_growth_policy_parity.json' if growth else 'paged_policy_parity.json'),dict(passed=True,max_policy_error=worst))
    if trace:
        # Force regeneration from the frozen specification, not a cached row.
        traced.evict(needed=2**40)
        assert not traced.journal['partitions']
        for history in list(plan.index)[-30:]:
            seat=history.bit_count()%2
            if paged.block(seat).covers(history):
                torch.testing.assert_close(traced.block(seat).rows(history),paged.block(seat).rows(history),atol=2e-4,rtol=2e-4)
        atomic(OUT/'trace_policy_parity.json',dict(passed=True,max_policy_error=worst))
    shutil.rmtree(folder)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--growth',action='store_true');parser.add_argument('--trace',action='store_true')
    args=parser.parse_args();main(args.growth,args.trace)
