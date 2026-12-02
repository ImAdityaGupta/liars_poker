"""Direct selected-path reaches and multi-growth CFR parity on random games."""
import torch
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_combinatorial_tree import CombinatorialTree
from scripts.pbs_selected_reaches import selected_reaches
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(pages=False,graphs=False,global_children=False,hands=11,stable=False,private=False):
    torch.set_num_threads(1);torch.manual_seed(29112917)
    k,h=16,hands;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda');y=torch.rand_like(x);x[0,0]=0;y[0,1]=0
    args=dict(target_nodes=700,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',
        early_average=True,raw_children=True,fast_storage=True,fast_children=True,raw_child_limit=2**30)
    ref=StreamingOpening(d,t,net,x,y,**args)
    candidate=StreamingOpening(d,t,net,x,y,global_children=global_children,fast_cf=global_children,**args)
    candidate.merge_children=stable and global_children
    max_reach=0.;max_state=0.
    for stage in range(3):
        items=[]
        for pi,plan in enumerate(ref.plans):
            tree=CombinatorialTree(k,plan['second'],0,'cpu',4)
            if len(tree.boundary)<3:continue
            for bi in range(plan['batch']):
                leaf=(stage*(len(tree.boundary)//3)+bi)%len(tree.boundary)
                node=int(tree.boundary[leaf]);history=plan['histories'][bi]|(tree.masks[node]<<(plan['second']+1))
                items.append(dict(plan=pi,batch=bi,leaf=leaf,last=int(tree.lasts[node]),history=str(history)))
        ref.grow(items);candidate.grow(items);candidate.overlay.fast_paths=True
        ref.overlay.stable_math=stable;candidate.overlay.stable_math=stable
        ref.overlay.private_graphs=private;candidate.overlay.private_graphs=private
        candidate.overlay.coalesced_children=pages
        candidate.overlay.graph_children=graphs
        for pi in ref.overlay.parent_items:
            plan=ref.plans[pi];e=ref.engine(plan)
            for seat in (0,1):
                e.reg[seat].uniform_();e.normalize(e.reg[seat],seat,out=e.p[seat])
            prefix=[torch.rand(plan['batch'],h,device='cuda') for _ in (0,1)];prefix[0][:,0]=0
            rr=e.scratch_reaches(e.p,*prefix)
            rows=ref.overlay.parent_items[pi]
            batches=torch.tensor([r['batch'] for r in rows],device='cuda')
            leaves=torch.tensor([r['leaf'] for r in rows],device='cuda')
            expected=[z[batches,e.tree.boundary[leaves]].clone() for z in rr]
            actual=selected_reaches(ref.overlay,pi,e,prefix)
            for a,b in zip(expected,actual):
                max_reach=max(max_reach,float((a-b).abs().max()));torch.testing.assert_close(a,b,atol=0,rtol=0)
        ref.advance(6);candidate.advance(6)
        if pages:
            candidate.codec.pool.compact(v for row in candidate.store.frames.values() for v in row.values())
        ref.advance(6);candidate.advance(6)
        for pi in range(len(ref.plans)):
            pairs=[(ref.load_part(pi),candidate.load_part(pi))]
            if global_children and pi in candidate.global_manager.meta:
                manager=candidate.global_manager;e=pairs[0][1];base,end=manager.offsets[pi]
                for seat in (0,1):
                    batch,_,_,actions,_=manager.meta[pi][seat]
                    expected=e.p[seat][batch[:,None],actions.long()]
                    actual=manager.prob[base:end,seat*2:seat*2+2]
                    torch.testing.assert_close(expected,actual,atol=0,rtol=0)
            for a,b in pairs:
                for (_,u),(_,v) in zip(state_arrays(a),state_arrays(b)):
                    if u.numel():
                        max_state=max(max_state,float((u-v).abs().max()))
                        torch.testing.assert_close(u,v,atol=2e-7 if global_children else 0,rtol=2e-5 if global_children else 0)
            for ga,gb in zip(ref.overlay.groups[pi],candidate.overlay.groups[pi]):
                a=ref.overlay.load_child(ga);b=candidate.overlay.load_child(gb)
                for (_,u),(_,v) in zip(state_arrays(a),state_arrays(b)):
                    if u.numel():
                        max_state=max(max_state,float((u-v).abs().max()))
                        torch.testing.assert_close(u,v,atol=2e-7 if global_children else 0,rtol=2e-5 if global_children else 0)
        torch.testing.assert_close(ref.early.host,candidate.early.host,atol=2e-6 if global_children else 0,rtol=2e-5 if global_children else 0)
        event(stage='selected_reaches_parity',updates=ref.iteration,max_reach_error=max_reach,max_state_error=max_state)
    counts={}
    if pages and not global_children:
        backend=candidate.overlay.child_pages
        counts=dict(page_hits=backend.hits,page_fallbacks=backend.fallbacks,page_rebuilds=backend.rebuilds)
        assert backend.hits>0,counts
    atomic(OUT/(f'global_children_stable_h{hands}.json' if stable else f'global_children_parity_h{hands}.json' if global_children and hands!=11 else 'global_children_parity.json' if global_children else 'child_graph_parity.json' if graphs else 'child_pages_parity.json' if pages else 'selected_reaches_parity.json'),
           dict(passed=True,updates=ref.iteration,max_reach_error=max_reach,max_state_error=max_state,**counts))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--pages',action='store_true');p.add_argument('--graphs',action='store_true')
    p.add_argument('--global-children',action='store_true')
    p.add_argument('--hands',type=int,default=11)
    p.add_argument('--stable',action='store_true');p.add_argument('--private',action='store_true')
    a=p.parse_args();main(a.pages or a.graphs,a.graphs,a.global_children,a.hands,a.stable,a.private)
