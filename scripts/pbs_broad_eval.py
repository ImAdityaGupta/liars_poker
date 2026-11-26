"""Fixed-opponent pools scheduled in increasing latest claim across all turns."""
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_batched_eval import PackedTrees
from scripts.pbs30_range_eval import action_marginal,condition_action,fractional_summary
from scripts.pbs_match_controls import action_baselines,action_correction,summarize_controlled


@torch.no_grad()
def evaluate_broad(search,opponent,games,log,updates=512,seed=2026110502,controls=True,coefficients=None,
                         opening_depth=2,stream_root=False,cohort_size=None,cohort_callback=None,extra_controls=None,
                         opening_budgets=None,paired_opponents=False):
    started=time.perf_counter();device=search.d.device;h,k=len(search.d),search.t.shape[-1]
    opponents=opponent if isinstance(opponent,(list,tuple)) else [opponent]
    if opening_budgets is not None:
        assert len(opening_budgets)==len(opponents) and all(u>=1 for u in opening_budgets)
        assert hasattr(search,'stream_opening'), 'Budget comparison requires streaming opening'
        assert all(search.budget(-1,u)==u for u in opening_budgets), 'Opening budget was capped'
    counts=[int(games)]*len(opponents) if isinstance(games,int) else list(games)
    assert len(counts)==len(opponents) and all(g>0 for g in counts)
    offsets=np.cumsum([0]+[2*g for g in counts]);n=int(offsets[-1])
    seat=torch.cat([torch.arange(2,device=device).repeat_interleave(g) for g in counts])
    opid=torch.cat([torch.full((2*g,),o,device=device) for o,g in enumerate(counts)])
    within=np.concatenate([np.tile(np.arange(g),2) for g in counts])
    uniforms=torch.cat([torch.rand((g,k+1,2),device=device,dtype=torch.float64,
        generator=torch.Generator(device=device).manual_seed(seed+(0 if paired_opponents else o)*1000000007+s*1000003)) for o,g in enumerate(counts) for s in (0,1)])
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
    extra_names=[] if extra_controls is None else list(extra_controls.names)
    cv=torch.zeros((n,2+len(extra_names)),device=device,dtype=torch.float64);packed=PackedTrees(search)
    weights=torch.arange(1,updates+1,device=device,dtype=torch.float32)
    solve_seconds=0.;control_seconds=0.;queries=0
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    def advance(group,last,policy,steps=2,shared=False,belief_policy=None,root_actor=0,forest=None):
        nonlocal control_seconds
        nodes=np.zeros(len(group),dtype=np.int64) if forest is None else forest.root_nodes.cpu().numpy()
        if forest is not None:
            shared=True
            packed.cache[last]={key:getattr(forest,key).cpu().numpy() for key in ('offsets','degrees','column','child')}
            packed.cache[last]['e']=forest.e
        alive=np.arange(len(group))
        for step in range(steps+1):
            actor=(root_actor+step)%2
            if not len(alive):break
            degree_now=packed.get(last)['degrees'][nodes[alive]]
            boundary=degree_now==0
            if boundary.any():
                finished=group[alive[boundary]]; pending[finished]=True
                lasts[finished]=[int(v).bit_length()-1 for v in histories[finished]]
                alive=alive[~boundary]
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
                b=action_baselines(search,joint[ids],actual,p,cols,legal,current,ax[ids],ay[ids],actor,seat[ids])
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
            alive=following
    sync();begin=time.perf_counter()
    allids=torch.arange(n,device=device)
    if hasattr(search,'stream_opening'):
        count=search.budget(-1,updates) if opening_budgets is None else max(opening_budgets)
        if opening_budgets is None:
            root_weights=torch.arange(1,count+1,device=device,dtype=torch.float32)
            root_draws=sample(root_weights,allids,0,1)+1
        else:
            root_draws=torch.empty(n,device=device,dtype=torch.long)
            for oi,u in enumerate(opening_budgets):
                ids=allids[opid==oi]
                root_draws[ids]=sample(torch.arange(1,u+1,device=device,dtype=torch.float32),ids,0,1)+1
        def consume(ids,p,b):
            advance(ids.cpu().numpy(),-1,p,steps=search.tree(-1,0).depth,shared=True,belief_policy=b)
        search.stream_opening(root_draws,count,consume,values=False,log=log)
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
    cohort_size=max(counts) if cohort_size is None else cohort_size
    for cohort_begin in range(0,max(counts),cohort_size):
        cohort_end=min(max(counts),cohort_begin+cohort_size)
        cohort=(within>=cohort_begin)&(within<cohort_end)
        for last in range(k):
            for block_actor in (0,1):
                actors=np.array([int(v).bit_count()%2 for v in histories])
                group=np.flatnonzero(pending&(lasts==last)&cohort&(actors==block_actor))
                if not len(group):continue
                pending[group]=False;ids=torch.as_tensor(group,device=device)
                ply=torch.as_tensor([int(v).bit_count() for v in histories[group]],device=device)
                log(kind='claim_order_search_start',last=last,queries=len(group),
                    pending=int(pending.sum())+len(group),completed=int(torch.isfinite(result).sum()),
                    total=n,cohort_end=cohort_end,seconds=time.perf_counter()-started)
                count=search.budget(last,updates) if hasattr(search,'budget') else updates
                local_weights=torch.arange(1,count+1,device=device,dtype=torch.float32)
                draws=sample(local_weights,ids,ply,1)+1;sync();begin=time.perf_counter()
                cap=search.batch(last,block_actor) if getattr(search,'requires_history',False) else len(group)
                for start in range(0,len(group),cap):
                    part=group[start:start+cap];ix=ids[start:start+cap]
                    if hasattr(search,'set_histories'):search.set_histories(histories[part].tolist())
                    solved=search.solve(last,block_actor,xx[ix],yy[ix],count,draws[start:start+cap],values=False)
                    p=solved['sampled_policy'];bp=solved.get('belief_policy')
                    depth=search.tree(last,block_actor).depth
                    advance(part,last,p,steps=depth,belief_policy=bp,root_actor=block_actor,forest=solved.get('forest'));del p,bp,solved
                sync();elapsed=time.perf_counter()-begin;solve_seconds+=elapsed;queries+=len(group)
                log(kind='claim_order_search',last=last,queries=len(group),search_seconds=elapsed,
                    pending=int(pending.sum()),completed=int(torch.isfinite(result).sum()),total=n,
                    cohort_end=cohort_end,seconds=time.perf_counter()-started)
        assert not (pending&cohort).any()
        if cohort_callback:
            records=[]
            for oi,g in enumerate(counts):
                end=min(g,cohort_end);start=int(offsets[oi])
                records.append(dict(completed_per_seat=end,opponent=getattr(opponents[oi],'tag','fixed'),
                    scores=[result[start+s*g:start+s*g+end].cpu().tolist() for s in (0,1)],
                    controls=[cv[start+s*g:start+s*g+end].cpu().tolist() for s in (0,1)]))
            cohort_callback(dict(**(records[0] if len(records)==1 else dict(comparisons=records)),
                opening_seconds=opening_seconds,seconds=time.perf_counter()-started))
    assert not pending.any()
    scores=result.cpu().numpy();control_values=cv.cpu().numpy()
    assert np.isfinite(scores).all() and scores.min()>=-1e-10 and scores.max()<=1+1e-10
    comparisons=[]
    for oi,op in enumerate(opponents):
        g=counts[oi];start=int(offsets[oi])
        raw=[scores[start+s*g:start+(s+1)*g].tolist() for s in (0,1)]
        ctrl=[control_values[start+s*g:start+(s+1)*g].tolist() for s in (0,1)]
        co=coefficients if len(opponents)==1 or coefficients is None else coefficients[oi]
        stats=[summarize_controlled(raw[s],ctrl[s],co[s]) if controls and co is not None else fractional_summary(raw[s]) for s in (0,1)]
        gap=100-sum(s['win_percent'] for s in stats);radius=196*sum(s['standard_error']**2 for s in stats)**.5
        comparisons.append(dict(seats=stats,scores=raw,controls=ctrl,opponent=getattr(op,'tag','fixed'),gap_percent=gap,gap_ci95=[gap-radius,gap+radius]))
    sync()
    common=dict(complete=True,seconds=time.perf_counter()-started,solve_seconds=solve_seconds,
        control_seconds=control_seconds,search_queries=queries,updates=updates,seed=seed,
        games_per_seat=games,particles=1,batch=n,metric='fixed-opponent head-to-head, not exploitability',
        opening_depth=opening_depth,opening_seconds=opening_seconds,
        timing_synchronized=True,scheduler='ascending latest claim across turns and seats')
    if extra_controls is not None:
        common.update(control_names=['neural','call']+extra_names,extra_control_stats=extra_controls.stats())
    if opening_budgets is not None:
        common.update(opening_budgets=list(opening_budgets),paired_opponents=paired_opponents)
        for record,budget in zip(comparisons,opening_budgets):record['opening_updates']=budget
    return {**common,**comparisons[0]} if len(comparisons)==1 else dict(**common,comparisons=comparisons)
