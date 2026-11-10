"""Fixed-size, both-seat trajectory pools; fixed-policy matches only.

The policy and internal search PBS match the old evaluator. Independent RNG
streams are indexed by seat/trajectory/ply, so pooling and dispatch order do
not change which random draws a trajectory receives. Finish the prespecified
pool before reporting scores; never select only fast-finishing trajectories.
"""
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_batched_eval import PackedTrees
from scripts.pbs30_range_eval import action_marginal,condition_action,fractional_summary
from scripts.pbs_match_controls import action_baselines,action_correction,summarize_controlled


@torch.no_grad()
def evaluate_pool(search,opponent,games,log,updates=512,seed=2026110502,controls=True,coefficients=None):
    start=time.perf_counter();device=search.d.device;h,k=len(search.d),search.t.shape[-1]
    opponents=opponent if isinstance(opponent,(tuple,list)) else [opponent]
    n=2*games*len(opponents);seat=torch.arange(2,device=device).repeat_interleave(games).repeat(len(opponents))
    opponent_id=torch.arange(len(opponents),device=device).repeat_interleave(2*games)
    uniforms=torch.cat([torch.rand((games,k+1,2),device=device,dtype=torch.float64,
        generator=torch.Generator(device=device).manual_seed(seed+o*1000000007+s*1000003)) for o in range(len(opponents)) for s in (0,1)])
    def sample(p,ids,ply,channel):
        cdf=(p.double()/p.double().sum(-1,keepdim=True)).cumsum(-1)
        if cdf.ndim==1:cdf=cdf.expand(len(ids),-1)
        return (uniforms[ids,ply,channel,None]>=cdf).sum(-1).clamp_max(cdf.shape[-1]-1)
    root=search.d.new_full((1,h),1/h);xx=root.expand(n,-1).clone();yy=xx.clone()
    ax,ay=xx.clone(),yy.clone()
    deal=search.d.double()/search.d.double().sum();joint=deal.expand(n,-1,-1).clone()
    truth=search.t.double();weights=torch.arange(1,updates+1,device=device,dtype=torch.float32)
    opening=search.solve(-1,0,root,root,updates,values=False,trace=True)['trace']
    allids=torch.arange(n,device=device)
    policy=opening[sample(weights,allids,0,1)].clone();del opening
    histories=np.zeros(n,dtype=object if k>63 else np.int64)
    nodes=np.zeros(n,dtype=np.int64);roots=np.full(n,-1,dtype=np.int64)
    result=torch.full((n,),float('nan'),device=device,dtype=torch.float64)
    cv=torch.zeros((n,2),device=device,dtype=torch.float64)
    alive=np.arange(n);packed=PackedTrees(search);solve_seconds=0.;control_seconds=0.
    for ply in range(k+1):
        if not len(alive):break
        actor=ply%2;ids=torch.as_tensor(alive,device=device)
        edges,columns,children,degree=packed.at(roots[alive],nodes[alive],k)
        et=torch.as_tensor(edges,device=device);cols=torch.as_tensor(columns,device=device)
        legal=torch.arange(k+1,device=device)[None]<torch.as_tensor(degree,device=device)[:,None]
        actual=policy[ids[:,None],et].clone()
        for oi,op in enumerate(opponents):
            opp=((seat[ids]!=actor)&(opponent_id[ids]==oi)).nonzero().flatten()
            if len(opp):
                positions=opp.cpu().numpy();hs=histories[alive[positions]].tolist()
                if hasattr(op,'tensor_probabilities'):ps=op.tensor_probabilities(hs,actor)
                else:ps=torch.as_tensor(np.stack(op.probabilities(hs,actor)),device=device)
                actual[opp]=ps.transpose(1,2).gather(1,cols[opp,:,None].expand(-1,-1,h))
        actual*=legal[:,:,None]
        assert bool(torch.isfinite(actual).all()) and bool((actual>=0).all())
        den=actual.sum(1,keepdim=True);assert bool((den>0).all());actual/=den
        p=action_marginal(joint[ids],actual,actor);chosen=sample(p,ids,ply,0)
        if controls:
            if device.type=='cuda':torch.cuda.synchronize()
            began=time.perf_counter()
            last=torch.as_tensor([int(v).bit_length()-1 for v in histories[alive]],device=device)
            b=action_baselines(search,joint[ids],actual,p,cols,legal,last,ax[ids],ay[ids],actor,seat[ids])
            cv[ids]+=action_correction(p,b,chosen)
            if device.type=='cuda':torch.cuda.synchronize()
            control_seconds+=time.perf_counter()-began
        likelihood=actual[torch.arange(len(alive),device=device),chosen].double()
        posterior=condition_action(joint[ids],likelihood,actor);joint[ids]=posterior
        selected=chosen.cpu().numpy();actions=columns[np.arange(len(alive)),selected]
        calls=actions==0
        if calls.any():
            done=torch.as_tensor(alive[calls],device=device)
            last=torch.as_tensor([int(v).bit_length()-1 for v in histories[alive[calls]]],device=device)
            assert bool((last>=0).all())
            holds=truth[:,:,last].permute(2,0,1)
            win=torch.where((seat[done]!=actor)[:,None,None],holds,1-holds)
            result[done]=(joint[done]*win).sum((1,2))
        raised=~calls;following=alive[raised]
        if not len(following):alive=following;continue
        target=torch.as_tensor(following,device=device)
        edge=torch.as_tensor(edges[np.arange(len(alive)),selected][raised],device=device)
        if actor==0:xx[target]=valid_range(xx[target]*policy[target,edge])
        else:yy[target]=valid_range(yy[target]*policy[target,edge])
        if controls:
            like=likelihood[torch.as_tensor(raised,device=device)].float()
            if actor==0:ax[target]=valid_range(ax[target]*like)
            else:ay[target]=valid_range(ay[target]*like)
        nodes[following]=children[np.arange(len(alive)),selected][raised]
        histories[following]=[int(v)|(1<<(int(a)-1)) for v,a in zip(histories[following],actions[raised])]
        if actor==1:
            lasts=np.array([int(v).bit_length()-1 for v in histories[following]])
            for last in np.unique(lasts):
                group=following[lasts==last];g=torch.as_tensor(group,device=device)
                draws=sample(weights,g,ply+1,1)+1
                if device.type=='cuda':torch.cuda.synchronize()
                began=time.perf_counter()
                new=search.solve(int(last),0,xx[g],yy[g],updates,draws,values=False)['sampled_policy']
                policy[g,:new.shape[1]]=new
                if device.type=='cuda':torch.cuda.synchronize()
                solve_seconds+=time.perf_counter()-began
                roots[group],nodes[group]=last,0
                log(kind='pool_search',ply=ply,last=int(last),queries=len(group),seconds=time.perf_counter()-began)
        alive=following
        log(kind='pool_ply',ply=ply,active=len(alive),total=n,seconds=time.perf_counter()-start)
    scores=result.cpu().numpy();controls_np=cv.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=-1e-10 and scores.max()<=1+1e-10
    comparisons=[]
    for oi,op in enumerate(opponents):
        raw=[scores[(2*oi+s)*games:(2*oi+s+1)*games].tolist() for s in (0,1)]
        controls_list=[controls_np[(2*oi+s)*games:(2*oi+s+1)*games].tolist() for s in (0,1)]
        summaries=[fractional_summary(y) for y in raw]
        co=coefficients if len(opponents)==1 or coefficients is None else coefficients[oi]
        if controls and co is not None:
            summaries=[summarize_controlled(raw[s],controls_list[s],co[s]) for s in (0,1)]
        gap=100-sum(s['win_percent'] for s in summaries)
        radius=196*sum(s['standard_error']**2 for s in summaries)**.5
        comparisons.append(dict(seats=summaries,scores=raw,controls=controls_list,
            opponent=getattr(op,'tag','fixed'),gap_percent=gap,gap_ci95=[gap-radius,gap+radius]))
    torch.cuda.synchronize() if device.type=='cuda' else None
    common=dict(complete=True,
        seconds=time.perf_counter()-start,solve_seconds=solve_seconds,control_seconds=control_seconds,
        updates=updates,seed=seed,games_per_seat=games,particles=1,batch=n,
        metric='fixed-opponent head-to-head, not exploitability',timing_synchronized=True)
    return {**common,**comparisons[0]} if len(opponents)==1 else dict(**common,comparisons=comparisons)
