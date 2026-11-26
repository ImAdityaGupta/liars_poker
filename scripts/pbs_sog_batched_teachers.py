"""Reusable mixed-claim teachers for a frozen coherent continuation game.

Each (actor, claim bin, terminal/nonterminal) group shares a restricted tree.
Grow it once, compile once, then reset regrets and replace all root inputs for
each independent batch. This changes how expansion budget is shared; it does
not equate shared growth with independently selected trees.
"""
import collections,gc,time
import torch
from scripts.pbs_sog_mixed_roots import MixedRootChoiceSearch,MixedRootChoiceEngine
from scripts.run_pbs_sog import history_for


@torch.no_grad()
def mixed_teacher_batches(d,t,net,rows,*,updates=128,batch=32,span=8,
                          extra_edges=4096,generation=0,graph=True,
                          gap_target=0.,max_updates=512,relative_average=False):
    if relative_average:
        from scripts.pbs_sog_matrix_recipe import RelativeMixedChoiceEngine
        engine_class=RelativeMixedChoiceEngine
    else:engine_class=MixedRootChoiceEngine
    groups=collections.defaultdict(list)
    for row in rows:
        assert row['last']>=0,'The uniform opening is not a continuation query'
        groups[row['actor'],row['last']//span,t.shape[-1]-row['last']-1<=10].append(row)
    for key,group in sorted(groups.items()):
        actor=key[0];lower=min(r['last'] for r in group);width=min(batch,len(group))
        # Spread the growth seed across the available latest claims.
        bylast=collections.defaultdict(list)
        for r in group:bylast[r['last']].append(r)
        ordered=[v[i] for i in range(max(map(len,bylast.values()))) for _,v in sorted(bylast.items()) if i<len(v)]
        seed=ordered[:width];x=torch.stack([r['x'] for r in seed]).to(d);y=torch.stack([r['y'] for r in seed]).to(d)
        start=time.perf_counter()
        q=MixedRootChoiceSearch(d,t,net,actual_lasts=[r['last'] for r in seed],updates=16,
            extra_edges=extra_edges,graph=graph).solve(history_for(lower,actor),x,y)
        tree=q.e.tree;growth_seconds=time.perf_counter()-start
        del q;gc.collect()
        if d.is_cuda:torch.cuda.empty_cache()
        e=engine_class(tree,d,t,width,net=net,actual_lasts=[r['last'] for r in seed],graph=graph)
        start=time.perf_counter();e.compile(x,y)
        if d.is_cuda:torch.cuda.synchronize()
        compile_seconds=time.perf_counter()-start
        try:
            for begin in range(0,len(ordered),width):
                actual=ordered[begin:begin+width];padded=actual+[actual[-1]]*(width-len(actual))
                x=torch.stack([r['x'] for r in padded]).to(d);y=torch.stack([r['y'] for r in padded]).to(d)
                e.set_roots([r['last'] for r in padded]);e.configure(x,y)
                start=time.perf_counter();e.advance(updates);p,reach,v,br=e.inspect()
                masses=(y@d.T,x@d);joint=(x*masses[0]).sum(1)
                gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint.clamp_min(1e-30)
                while gap_target and float(gap[:len(actual)].max())>gap_target and int(e.counter)<max_updates:
                    del p,reach,v,br
                    e.advance(min(int(e.counter),max_updates-int(e.counter)))
                    p,reach,v,br=e.inspect()
                    gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint.clamp_min(1e-30)
                target=[v[s][:,0]/masses[s].clamp_min(1e-30) for s in (0,1)]
                assert all(torch.isfinite(z).all() and z.abs().max()<=1.001 for z in target)
                zero=sum((v[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint.clamp_min(1e-30)
                assert zero.abs().max()<2e-5
                gap=sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint.clamp_min(1e-30)
                output=[dict(r,v0=target[0][i].cpu(),v1=target[1][i].cpu(),teacher_updates=int(e.counter),
                    generation=generation,relative_frontier_average=relative_average,
                    target='explicit_game_average_policy_shared_tree') for i,r in enumerate(actual)]
                seconds=time.perf_counter()-start
                yield output,dict(batch=len(actual),compiled_batch=width,lower=lower,actor=actor,
                    claim_bin=key[1],terminal_group=key[2],edges=tree.e,seconds=seconds,
                    growth_seconds=growth_seconds if begin==0 else 0.,compile_seconds=compile_seconds if begin==0 else 0.,
                    updates=int(e.counter),local_gap=float(gap[:len(actual)].mean()),
                    max_local_gap=float(gap[:len(actual)].max()),zero_sum_error=float(zero[:len(actual)].abs().max()),
                    relative_frontier_average=relative_average)
                del p,reach,v,br,target,masses,joint,zero,gap,output
        finally:e.close()
        del e,tree,x,y;gc.collect()
        if d.is_cuda:torch.cuda.empty_cache()
