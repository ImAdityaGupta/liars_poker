"""Experimental CFR-AVG-style leaf extrapolation, linear averaging, CFR+ regrets.

This implements the empirical (not theoretically certified) value extrapolation
idea from ReBeL Appendix I. Counterfactual values include opponent reach before
extrapolation, important with correlated dealt hands and unnormalized reaches.
Only average-policy deployment is supported here; sampled deployment would need
separate sampled action and average belief-propagation strategies.
"""
import torch


@torch.no_grad()
def solve_cfr_avg(tree,x,y,updates,model,observer=None,observe_every=0):
    if not len(tree.boundary):
        return tree.solve(x,y,updates=updates,compute_values=False,evaluate_result=False)
    b=len(x);p=tree.uniform.expand(b,-1,-1).clone();reg=torch.zeros_like(p);average=torch.zeros_like(p)
    ids=tree.boundary;last=tree.lasts[ids].expand(b,-1).reshape(-1)
    actor=(tree.actor+tree.depth)%2
    previous=[p.new_zeros((b,len(ids),tree.h)) for _ in (0,1)]
    counter=p.new_zeros(());weight_sum=p.new_zeros(())
    masks=[(tree.actors[tree.parent]==s).nonzero().flatten() for s in (0,1)]
    def step():
        r=tree.reaches(p,x,y);counter.add_(1)
        own=torch.where(tree.actors[tree.parent][None,:,None]==0,r[0][:,tree.parent],r[1][:,tree.parent])
        average.add_(counter*own*p)
        avg=tree.normalize_strategy(average);ar=tree.reaches(avg,x,y)
        values=model(last,ar[0][:,ids].reshape(-1,tree.h),ar[1][:,ids].reshape(-1,tree.h),actor)
        current=[];new_weight=weight_sum+counter
        for seat in (0,1):
            mass=ar[1-seat][:,ids]@(tree.d.T if seat==0 else tree.d)
            cf=values[seat].reshape(b,-1,tree.h)*mass
            current.append((new_weight*cf-weight_sum*previous[seat])/counter)
            previous[seat].copy_(cf)
        weight_sum.copy_(new_weight)
        v,q=tree.backup(p,r,leaf_values=current)
        for seat in (0,1):
            mask=masks[seat]
            reg[:,mask]=(reg[:,mask]+q[seat][:,mask]-v[seat][:,tree.parent[mask]]).clamp_min(0)
        p.copy_(tree.normalize_strategy(reg))
    def reset():
        p.copy_(tree.uniform);reg.zero_();average.zero_();counter.zero_();weight_sum.zero_()
        for z in previous:z.zero_()
    graph=None
    if tree.device.type=='cuda':
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):step()
        torch.cuda.current_stream().wait_stream(stream);reset()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):step()
        reset()
    for iteration in range(1,updates+1):
        if graph is None:step()
        else:graph.replay()
        if observer is not None and observe_every and iteration%observe_every==0:
            avg=tree.normalize_strategy(average);observer(iteration,avg,tree.reaches(avg,x,y))
    return dict(policy=tree.normalize_strategy(average),sampled_policy=None,updates=updates)
