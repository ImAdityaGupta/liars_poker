"""Two frozen search agents with independent private blocks and belief states.

The evaluator's actual joint posterior is never passed to either search agent.
Four-ply openings are streamed twice: retain the first two levels, then retain
only the two remaining levels below the public prefixes actually encountered.
Neither a population of full opening policies nor a finite seed approximation
is needed. All compact policy rows are kept on CPU between solves.
"""
import gc,time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_match_controls import action_baselines,action_correction


class CompactBlock:
    def __init__(self,records):self.records=records
    def row(self,history):return self.records.get(int(history))


def extract_block(tree,p,b,base_history,node=0,local=0,levels=None):
    """Copy a contiguous descendant slice, not the whole four-ply policy."""
    if not hasattr(tree,'_pair_topology'):
        tree._pair_topology=(tree.offsets.cpu().numpy(),tree.degrees.cpu().numpy().astype(int),
            tree.column.cpu().numpy(),tree.child.cpu().numpy())
    offsets,degrees,columns,children=tree._pair_topology
    frontier=[(int(node),int(base_history),0)];descriptors=[];edges=[]
    while frontier:
        node,history,depth=frontier.pop()
        if levels is not None and depth>=levels:continue
        start=int(offsets[node]);size=int(degrees[node])
        if not size:continue
        ee=np.arange(start,start+size);pos=len(edges);edges.extend(ee.tolist())
        descriptors.append((history,pos,size,columns[ee].copy()))
        for e in ee:
            if columns[e]>0:frontier.append((int(children[e]),history|(1<<(int(columns[e])-1)),depth+1))
    ix=torch.as_tensor(edges,device=p.device,dtype=torch.long)
    pp=p[local,ix].cpu();bb=b[local,ix].cpu()
    return CompactBlock({h:(cols,pp[pos:pos+size],bb[pos:pos+size]) for h,pos,size,cols in descriptors})


@torch.no_grad()
def opening_blocks(search,draws,histories,updates,log):
    """One deterministic solve, extracting independent requested private iterates."""
    blocks=[None]*len(draws);device=search.d.device
    if hasattr(search,'stream_opening'):
        tree=search.tree(-1,0);index={m:i for i,m in enumerate(tree.masks)}
        def consume(ids,p,b):
            # Reuse identical (iterate, public prefix) records within this pool.
            shared={}
            for i in ids.tolist():
                h=int(histories[i])
                if h not in shared:shared[h]=extract_block(tree,p,b,h,index[h],levels=2)
                blocks[i]=shared[h]
        search.stream_opening(draws,updates,consume,values=False,log=log)
    else:
        assert all(h==0 for h in histories)
        root=search.d.new_full((1,len(search.d)),1/len(search.d))
        unique,inverse=torch.unique(draws,sorted=True,return_inverse=True)
        solved=search.solve(-1,0,root,root,updates,values=False,trace=True,trace_draws=unique.tolist())
        tree=search.tree(-1,0)
        cached=[extract_block(tree,solved['trace'][j:j+1],solved['belief_trace'][j:j+1],0) for j in range(len(unique))]
        blocks=[cached[j] for j in inverse.tolist()]
        del solved
        search.clear()
    assert all(b is not None for b in blocks)
    gc.collect()
    if device.type=='cuda':torch.cuda.empty_cache()
    return blocks


@torch.no_grad()
def evaluate_search_pair(searches,games,log,seed,updates=4096,extra_controls=None,controls=True,callback=None,control_provider=None):
    """Scores are for agent0, in both seats; each seat uses independent streams."""
    tick=time.perf_counter();d=searches[0].d;t=searches[0].t;device=d.device;h=len(d);k=t.shape[-1]
    n=2*games;seat=torch.arange(2,device=device).repeat_interleave(games)
    # Channel 0 chooses public actions; channels 1/2 are separate private seeds.
    us=torch.cat([torch.rand((games,k+1,3),device=device,dtype=torch.float64,
        generator=torch.Generator(device=device).manual_seed(seed+s*1000003)) for s in (0,1)])
    def draw(ids,ply,agent,last):
        count=searches[agent].budget(last,updates) if hasattr(searches[agent],'budget') else updates
        w=torch.arange(1,count+1,device=device,dtype=torch.float64);cdf=w.cumsum(0)/w.sum()
        return torch.searchsorted(cdf,us[ids,ply,agent+1].contiguous()).clamp_max(count-1)+1
    histories=[0]*n;alive=np.ones(n,dtype=bool)
    W=(d.double()/d.double().sum()).expand(n,-1,-1).clone()
    ranges=[[d.new_full((n,h),1/h),d.new_full((n,h),1/h)] for _ in searches]
    ax=d.new_full((n,h),1/h);ay=ax.clone()
    scores=torch.full((n,),float('nan'),device=device,dtype=torch.float64)
    if control_provider is not None and not controls:raise ValueError('Control provider requires controls=True')
    names=(['neural','call'] if control_provider is None else list(control_provider.names))+([] if extra_controls is None else extra_controls.names)
    cv=torch.zeros((n,len(names)),device=device,dtype=torch.float64)
    allids=torch.arange(n,device=device);opening_draws=[draw(allids,0,a,-1) for a in (0,1)]
    blocks=[];opening_seconds=0.;control_seconds=0.;solve_seconds=0.
    for a,search in enumerate(searches):
        begin=time.perf_counter();log(kind='pair_opening_start',agent=a,pass_number=1)
        blocks.append(opening_blocks(search,opening_draws[a],histories,updates,lambda **kw:log(agent=a,pass_number=1,**kw)))
        opening_seconds+=time.perf_counter()-begin
    for ply in range(k+1):
        group=np.flatnonzero(alive)
        if not len(group):break
        actor=ply%2
        for a,search in enumerate(searches):
            missing=[i for i in group if blocks[a][i].row(histories[i]) is None]
            if ply==2 and hasattr(search,'stream_opening') and search.tree(-1,0).depth>2 and missing:
                ids=torch.tensor(missing,device=device);begin=time.perf_counter()
                log(kind='pair_opening_start',agent=a,pass_number=2,queries=len(missing))
                got=opening_blocks(search,opening_draws[a][ids],[histories[i] for i in missing],updates,
                    lambda **kw:log(agent=a,pass_number=2,**kw))
                for i,b in zip(missing,got):blocks[a][i]=b
                opening_seconds+=time.perf_counter()-begin
                missing=[]
            for last in sorted({histories[i].bit_length()-1 for i in missing}):
                same=[i for i in missing if histories[i].bit_length()-1==last]
                cap=search.batch(last,actor);begin=time.perf_counter()
                for start in range(0,len(same),cap):
                    part=same[start:start+cap];ids=torch.tensor(part,device=device)
                    if hasattr(search,'set_histories'):search.set_histories([histories[i] for i in part])
                    got=search.solve(last,actor,ranges[a][0][ids],ranges[a][1][ids],updates,draw(ids,ply,a,last),values=False)
                    tree=got.get('forest',search.tree(last,actor));p=got['sampled_policy'];b=got['belief_policy']
                    for j,i in enumerate(part):
                        forest='forest' in got
                        blocks[a][i]=extract_block(tree,p,b,histories[i],int(tree.root_nodes[j]) if forest else 0,0 if forest else j)
                    del got,p,b
                search.clear();gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
                elapsed=time.perf_counter()-begin;solve_seconds+=elapsed
                log(kind='pair_local_search',agent=a,ply=ply,last=last,queries=len(same),seconds=elapsed,
                    completed=int((~alive).sum()),total=n)
        ids=torch.tensor(group,device=device);actual=d.new_zeros((len(group),k+1,h));beliefs=[torch.zeros_like(actual) for _ in searches]
        for j,i in enumerate(group):
            for a in (0,1):
                cols,p,b=blocks[a][i].row(histories[i]);ix=torch.tensor(cols,device=device)
                beliefs[a][j,ix]=b.to(device)
                if (actor==int(i>=games))==(a==0):actual[j,ix]=p.to(device)
        current=torch.tensor([histories[i].bit_length()-1 for i in group],device=device)
        columns=torch.arange(k+1,device=device).expand(len(group),-1)
        legal=(columns>current[:,None]+1)|(columns==0);legal[:,0]=current>=0
        actual*=legal[:,:,None];actual/=actual.sum(1,keepdim=True)
        p=action_marginal(W[ids],actual,actor);cdf=(p/p.sum(1,keepdim=True)).cumsum(1)
        chosen=(us[ids,ply,0,None]>=cdf).sum(1).clamp_max(k)
        if controls:
            begin=time.perf_counter()
            if control_provider is None:
                b=action_baselines(searches[0],W[ids],actual,p,columns,legal,current,ax[ids],ay[ids],actor,seat[ids])
            else:
                b=control_provider.baselines([histories[i] for i in group],W[ids],actual,p,columns,legal,current,actor,seat[ids])
                assert b.shape==(*p.shape,len(control_provider.names)) and bool(torch.isfinite(b).all())
            if extra_controls is not None:
                b=torch.cat((b,extra_controls.baselines([histories[i] for i in group],W[ids],actual,p,columns,legal,current,actor,seat[ids])),2)
            cv[ids]+=action_correction(p,b,chosen)
            if device.type=='cuda':torch.cuda.synchronize()
            control_seconds+=time.perf_counter()-begin
        like=actual[torch.arange(len(group),device=device),chosen]
        W[ids]=condition_action(W[ids],like.double(),actor)
        calls=chosen==0
        if calls.any():
            done=ids[calls];holds=t[:,:,current[calls]].permute(2,0,1).double()
            wins=torch.where((seat[done]!=actor)[:,None,None],holds,1-holds)
            scores[done]=(W[done]*wins).sum((1,2))
            for i in done.tolist():alive[i]=False;blocks[0][i]=blocks[1][i]=None
        raised=~calls;target=ids[raised]
        if len(target):
            for a in (0,1):
                bl=beliefs[a][torch.arange(len(group),device=device),chosen][raised]
                ranges[a][actor][target]=valid_range(ranges[a][actor][target]*bl)
            ar=ax if actor==0 else ay;ar[target]=valid_range(ar[target]*like[raised])
            for i,c in zip(target.tolist(),chosen[raised].tolist()):histories[i]|=1<<(c-1)
        log(kind='pair_ply_complete',ply=ply,completed=int((~alive).sum()),total=n,seconds=time.perf_counter()-tick)
        if callback:callback(dict(completed=int((~alive).sum()),total=n,ply=ply,seconds=time.perf_counter()-tick))
    assert not alive.any() and torch.isfinite(scores).all()
    return dict(complete=True,scores=[scores[s*games:(s+1)*games].cpu().tolist() for s in (0,1)],
        controls=[cv[s*games:(s+1)*games].cpu().tolist() for s in (0,1)],control_names=names,
        seed=seed,games_per_seat=games,seconds=time.perf_counter()-tick,opening_seconds=opening_seconds,
        solve_seconds=solve_seconds,control_seconds=control_seconds,
        extra_control_stats={} if extra_controls is None else extra_controls.stats(),
        control_provider_stats={} if control_provider is None else control_provider.stats(),
        metric='Fixed search-agent head-to-head; NOT exploitability',
        sampling='Independent private linear iterates; separate average-belief state per agent')
