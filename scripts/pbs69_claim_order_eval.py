"""Fixed-opponent pools scheduled in increasing latest claim across all turns."""
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_batched_eval import PackedTrees
from scripts.pbs30_range_eval import action_marginal,condition_action,fractional_summary
from scripts.pbs_match_controls import action_baselines,action_correction,summarize_controlled


@torch.no_grad()
def evaluate_claim_order(search,opponent,games,log,updates=512,seed=2026110502,controls=True,coefficients=None,
                         opening_depth=2,stream_root=False,cohort_size=None,cohort_callback=None,extra_controls=None,
                         resume_scores=None,control_provider=None):
    started=time.perf_counter();device=search.d.device;h,k=len(search.d),search.t.shape[-1]
    opponents=opponent if isinstance(opponent,(list,tuple)) else [opponent]
    n=2*games*len(opponents);seat=torch.arange(2,device=device).repeat_interleave(games).repeat(len(opponents))
    opid=torch.arange(len(opponents),device=device).repeat_interleave(2*games)
    uniforms=torch.cat([torch.rand((games,k+1,2),device=device,dtype=torch.float64,
        generator=torch.Generator(device=device).manual_seed(seed+o*1000000007+s*1000003)) for o in range(len(opponents)) for s in (0,1)])
    def sample(p,ids,ply,channel):
        cdf=(p.double()/p.double().sum(-1,keepdim=True)).cumsum(-1)
        if cdf.ndim==1:cdf=cdf.expand(len(ids),-1)
        return (uniforms[ids,ply,channel,None]>=cdf).sum(-1).clamp_max(cdf.shape[-1]-1)
    root=search.d.new_full((1,h),1/h);xx=root.expand(n,-1).clone();yy=xx.clone();ax=xx.clone();ay=xx.clone()
    deal=search.d.double()/search.d.double().sum();joint=deal.expand(n,-1,-1).clone();truth=search.t.double()
    histories=np.zeros(n,dtype=object if k>63 else np.int64)
    pending=np.zeros(n,dtype=bool);lasts=np.full(n,-1,dtype=np.int64)
    result=torch.full((n,),float('nan'),device=device,dtype=torch.float64)
    if extra_controls is not None and not controls:raise ValueError('Extra controls require controls=True')
    if control_provider is not None and not controls:raise ValueError('Control provider requires controls=True')
    base_names=['neural','call'] if control_provider is None else list(control_provider.names)
    extra_names=[] if extra_controls is None else list(extra_controls.names)
    cv=torch.zeros((n,len(base_names)+len(extra_names)),device=device,dtype=torch.float64);packed=PackedTrees(search)
    weights=torch.arange(1,updates+1,device=device,dtype=torch.float32)
    solve_seconds=0.;control_seconds=0.;queries=0
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    def advance(group,last,policy,steps=2,shared=False,belief_policy=None):
        nonlocal control_seconds
        nodes=np.zeros(len(group),dtype=np.int64);alive=np.arange(len(group))
        for step in range(steps):
            actor=step%2
            if not len(alive):break
            global_rows=group[alive];ids=torch.as_tensor(global_rows,device=device)
            local=torch.zeros(len(alive),device=device,dtype=torch.long) if shared else torch.as_tensor(alive,device=device)
            ply=torch.as_tensor([int(v).bit_count() for v in histories[global_rows]],device=device)
            assert bool((ply%2==actor).all())
            edges,columns,children,degree=packed.at(np.full(len(alive),last),nodes[alive],k)
            et=torch.as_tensor(edges,device=device);cols=torch.as_tensor(columns,device=device)
            legal=torch.arange(k+1,device=device)[None]<torch.as_tensor(degree,device=device)[:,None]
            actual=policy[local[:,None],et].clone()
            for oi,op in enumerate(opponents):
                opp=((seat[ids]!=actor)&(opid[ids]==oi)).nonzero().flatten()
                if len(opp):
                    hs=histories[global_rows[opp.cpu().numpy()]].tolist()
                    ps=op.tensor_probabilities(hs,actor) if hasattr(op,'tensor_probabilities') else torch.as_tensor(np.stack(op.probabilities(hs,actor)),device=device)
                    actual[opp]=ps.transpose(1,2).gather(1,cols[opp,:,None].expand(-1,-1,h))
            actual*=legal[:,:,None];den=actual.sum(1,keepdim=True)
            assert bool(torch.isfinite(actual).all()) and bool((actual>=0).all()) and bool((den>0).all())
            actual/=den;p=action_marginal(joint[ids],actual,actor);chosen=sample(p,ids,ply,0)
            if controls:
                sync();begin=time.perf_counter()
                current=torch.as_tensor([int(v).bit_length()-1 for v in histories[global_rows]],device=device)
                if control_provider is None:
                    b=action_baselines(search,joint[ids],actual,p,cols,legal,current,ax[ids],ay[ids],actor,seat[ids])
                else:
                    b=control_provider.baselines(histories[global_rows].tolist(),joint[ids],actual,p,cols,legal,current,actor,seat[ids])
                    assert b.shape==(*p.shape,len(base_names))
                    assert bool(torch.isfinite(b).all())
                if extra_controls is not None:
                    extra=extra_controls.baselines(histories[global_rows].tolist(),joint[ids],actual,p,cols,legal,current,actor,seat[ids])
                    b=torch.cat((b,extra),dim=2)
                cv[ids]+=action_correction(p,b,chosen);sync();control_seconds+=time.perf_counter()-begin
            likelihood=actual[torch.arange(len(alive),device=device),chosen].double()
            joint[ids]=condition_action(joint[ids],likelihood,actor)
            selected=chosen.cpu().numpy();actions=columns[np.arange(len(alive)),selected];calls=actions==0
            if calls.any():
                done=torch.as_tensor(global_rows[calls],device=device)
                current=torch.as_tensor([int(v).bit_length()-1 for v in histories[global_rows[calls]]],device=device)
                assert bool((current>=0).all())
                holds=truth[:,:,current].permute(2,0,1)
                win=torch.where((seat[done]!=actor)[:,None,None],holds,1-holds)
                result[done]=(joint[done]*win).sum((1,2))
            raised=~calls;following=alive[raised]
            if not len(following):break
            target=torch.as_tensor(group[following],device=device)
            edge=torch.as_tensor(edges[np.arange(len(alive)),selected][raised],device=device)
            local_next=torch.zeros(len(following),device=device,dtype=torch.long) if shared else torch.as_tensor(following,device=device)
            belief=policy if belief_policy is None else belief_policy
            if actor==0:xx[target]=valid_range(xx[target]*belief[local_next,edge])
            else:yy[target]=valid_range(yy[target]*belief[local_next,edge])
            if controls:
                like=likelihood[torch.as_tensor(raised,device=device)].float()
                if actor==0:ax[target]=valid_range(ax[target]*like)
                else:ay[target]=valid_range(ay[target]*like)
            nodes[following]=children[np.arange(len(alive)),selected][raised]
            histories[group[following]]=[int(v)|(1<<(int(a)-1)) for v,a in zip(histories[group[following]],actions[raised])]
            # A compressed/uneven tree may end a block before its maximum
            # depth. Never index node -1 as if it were another decision.
            boundary=(nodes[following]<0)|(step==steps-1)
            if boundary.any():
                ended=group[following[boundary]]
                # An odd boundary can only be the final legal raise. Its
                # forced CALL has exactly known payoff and zero action CV.
                odd=np.array([int(histories[i]).bit_count()%2 for i in ended],dtype=bool)
                if odd.any():
                    terminal=ended[odd]
                    assert all(int(histories[i]).bit_length()==k for i in terminal)
                    done=torch.as_tensor(terminal,device=device);caller=1-actor
                    win=torch.where((seat[done]!=caller)[:,None,None],truth[:,:,-1],1-truth[:,:,-1])
                    result[done]=(joint[done]*win).sum((1,2))
                ended=ended[~odd]
                pending[ended]=True
                lasts[ended]=[int(v).bit_length()-1 for v in histories[ended]]
                assert bool((lasts[ended]>last).all())
            alive=following[~boundary]
    sync();begin=time.perf_counter()
    allids=torch.arange(n,device=device)
    if hasattr(search,'stream_opening'):
        count=search.budget(-1,updates)
        root_weights=torch.arange(1,count+1,device=device,dtype=torch.float32)
        def consume(ids,p,b):
            advance(ids.cpu().numpy(),-1,p,steps=search.tree(-1,0).depth,shared=True,belief_policy=b)
        search.stream_opening(sample(root_weights,allids,0,1)+1,count,consume,values=False,log=log)
        opening_depth=search.tree(-1,0).depth
    elif stream_root:
        from scripts.pbs_deep_opening import stream_opening
        stream_opening(search,opening_depth,updates,sample(weights,allids,0,1)+1,advance,packed,log)
    else:
        assert opening_depth==2
        if hasattr(search,'set_histories'):search.set_histories([0])
        root_draws=sample(weights,allids,0,1)
        if getattr(search,'supports_selected_traces',False):
            unique,inverse=torch.unique(root_draws+1,sorted=True,return_inverse=True)
            solved=search.solve(-1,0,root,root,updates,values=False,trace=True,trace_draws=unique.tolist())
            opening=solved['trace'];p=opening[inverse].clone()
            bp=solved.get('belief_trace');bp=None if bp is None else bp[inverse].clone()
            del solved
        else:
            opening=search.solve(-1,0,root,root,updates,values=False,trace=True)['trace']
            p=opening[root_draws].clone();bp=None
        del opening
        advance(np.arange(n),-1,p,belief_policy=bp);del p,bp
    sync();solve_seconds+=time.perf_counter()-begin
    opening_seconds=time.perf_counter()-begin
    cohort_size=games if cohort_size is None else cohort_size
    completed_prefix=0
    if resume_scores is not None:
        assert len(opponents)==1 and not controls,'Cohort replay currently supports one opponent and raw integrated scores'
        assert len(resume_scores)==2 and len(resume_scores[0])==len(resume_scores[1])
        completed_prefix=len(resume_scores[0]);assert 0<=completed_prefix<=games
        assert np.isfinite(resume_scores).all()
        for s in (0,1):
            result[s*games:s*games+completed_prefix]=torch.as_tensor(resume_scores[s],device=device,dtype=result.dtype)
            pending[s*games:s*games+completed_prefix]=False
    for cohort_begin in range(completed_prefix,games,cohort_size):
        cohort_end=min(games,cohort_begin+cohort_size)
        cohort=np.tile((np.arange(games)>=cohort_begin)&(np.arange(games)<cohort_end),2*len(opponents))
        for last in range(k):
            group=np.flatnonzero(pending&(lasts==last)&cohort)
            if not len(group):continue
            pending[group]=False;ids=torch.as_tensor(group,device=device)
            ply=torch.as_tensor([int(v).bit_count() for v in histories[group]],device=device)
            log(kind='claim_order_search_start',last=last,queries=len(group),
                pending=int(pending.sum())+len(group),completed=int(torch.isfinite(result).sum()),
                total=n,cohort_end=cohort_end,seconds=time.perf_counter()-started)
            count=search.budget(last,updates) if hasattr(search,'budget') else updates
            local_weights=torch.arange(1,count+1,device=device,dtype=torch.float32)
            draws=sample(local_weights,ids,ply,1)+1;sync();begin=time.perf_counter()
            if hasattr(search,'set_histories'):search.set_histories(histories[group].tolist())
            depth=search.tree(last,0).depth
            # A terminal odd-depth tree includes a forced CALL after its final
            # raise. Finish that action so every surviving boundary is even.
            if hasattr(search,'stream_blocks'):
                # Deep policies can be large. Score each solved microbatch
                # immediately rather than concatenate every live root's table.
                def consume_block(start,end,p,b):
                    advance(group[start:end],last,p,steps=max(2,depth+depth%2),belief_policy=b)
                search.stream_blocks(last,0,xx[ids],yy[ids],count,draws,consume_block)
                sync();elapsed=time.perf_counter()-begin
            else:
                solved=search.solve(last,0,xx[ids],yy[ids],count,draws,values=False)
                p=solved['sampled_policy'];bp=solved.get('belief_policy')
                sync();elapsed=time.perf_counter()-begin
                advance(group,last,p,steps=max(2,depth+depth%2),belief_policy=bp);del p,bp,solved
            solve_seconds+=elapsed;queries+=len(group)
            log(kind='claim_order_search',last=last,queries=len(group),search_seconds=elapsed,
                pending=int(pending.sum()),completed=int(torch.isfinite(result).sum()),total=n,
                cohort_end=cohort_end,seconds=time.perf_counter()-started)
        assert not (pending&cohort).any()
        if cohort_callback:
            partials=[]
            for oi,op in enumerate(opponents):
                raw=[result[(2*oi+s)*games:(2*oi+s)*games+cohort_end].cpu().tolist() for s in (0,1)]
                ctrl=[cv[(2*oi+s)*games:(2*oi+s)*games+cohort_end].cpu().tolist() for s in (0,1)]
                partials.append(dict(scores=raw,controls=ctrl,opponent=getattr(op,'tag','fixed')))
            progress=dict(completed_per_seat=cohort_end,opening_seconds=opening_seconds,seconds=time.perf_counter()-started)
            cohort_callback(dict(**progress,**partials[0]) if len(opponents)==1 else dict(**progress,comparisons=partials))
    assert not pending.any()
    scores=result.cpu().numpy();control_values=cv.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=-1e-10 and scores.max()<=1+1e-10
    comparisons=[]
    for oi,op in enumerate(opponents):
        raw=[scores[(2*oi+s)*games:(2*oi+s+1)*games].tolist() for s in (0,1)]
        ctrl=[control_values[(2*oi+s)*games:(2*oi+s+1)*games].tolist() for s in (0,1)]
        co=coefficients if len(opponents)==1 or coefficients is None else coefficients[oi]
        stats=[summarize_controlled(raw[s],ctrl[s],co[s]) if controls and co is not None else fractional_summary(raw[s]) for s in (0,1)]
        gap=100-sum(s['win_percent'] for s in stats);radius=196*sum(s['standard_error']**2 for s in stats)**.5
        comparisons.append(dict(seats=stats,scores=raw,controls=ctrl,opponent=getattr(op,'tag','fixed'),gap_percent=gap,gap_ci95=[gap-radius,gap+radius]))
    sync()
    common=dict(complete=True,seconds=time.perf_counter()-started,solve_seconds=solve_seconds,
        control_seconds=control_seconds,search_queries=queries,updates=updates,seed=seed,
        games_per_seat=games,particles=1,batch=n,metric='fixed-opponent head-to-head, not exploitability',
        opening_depth=opening_depth,opening_seconds=opening_seconds,
        resumed_trajectories_per_seat=completed_prefix,
        timing_synchronized=True,scheduler='ascending latest claim across turns and seats')
    if controls:common['control_names']=base_names+extra_names
    if control_provider is not None:common['control_provider_stats']=control_provider.stats()
    if extra_controls is not None:
        common.update(extra_control_stats=extra_controls.stats())
    return {**common,**comparisons[0]} if len(comparisons)==1 else dict(**common,comparisons=comparisons)
