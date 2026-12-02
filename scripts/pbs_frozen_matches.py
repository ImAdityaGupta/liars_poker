"""Mixed committed/search-policy matches; integrate hands, sample public paths.

A011 retains its private sampled iterate for a whole block and updates its own
beliefs using that block's belief rows. Actual scoring posteriors stay private
to the evaluator. One opening pass extracts just the branches needed by all
matchups in a cohort, instead of rebuilding the opening twice per opponent.
"""
import gc
import math
import time
import numpy as np
import torch
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_pairwise_search_eval import CompactBlock,extract_block
from scripts.pbs_match_controls import action_correction


def iterate_draw(u, count):
    cdf=np.arange(1,count+1,dtype=np.float64).cumsum()
    return min(int(np.searchsorted(cdf/cdf[-1],u))+1,count)


def dense_record(block,history,k,device,belief=False):
    cols,p,b=block.row(history)
    result=torch.zeros(k+1,p.shape[-1],device=device,dtype=p.dtype)
    result[torch.as_tensor(cols,device=device)]=(b if belief else p).to(device)
    return result


def task_players(task):
    return [task['left'],task['right']] if task['seat']==0 else [task['right'],task['left']]


@torch.no_grad()
def opening_prefix(task,block,uniforms,d,k,policies):
    """Sample the two public moves needed to extract the rest of this block.

    This reads only saved opening rows. It never invokes a later resolver,
    computes a score, or feeds the true posterior into A011's search.
    """
    names=task_players(task);joint=d.double()[None]/d.double().sum();history=0;actions=[]
    for actor in (0,1):
        if names[actor]=='A011':
            p=dense_record(block,history,k,d.device)
            p=p/p.sum(0,keepdim=True)
        else:
            policy=policies[names[actor]][actor]
            assert policy.opening.covers(history)
            p=policy.opening.rows(history).to(d.device).T
        prob=action_marginal(joint,p[None],actor);prob/=prob.sum(-1,keepdim=True)
        action=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),uniforms[actor,0])),k)
        actions.append(action)
        if not action:return None,actions
        joint=condition_action(joint,p[action][None].double(),actor)
        history|=1<<(action-1)
    return history,actions


@torch.no_grad()
def prepare_openings(tasks,us,search,policies,log):
    """One canonical A011 solve for every requested private opening draw."""
    d,t=search.d,search.t;k=t.shape[-1]
    draws=torch.tensor([iterate_draw(us[i,0,1],search.budget(-1,4096)) for i in range(len(tasks))],device=d.device)
    tree=search.tree(-1,0);index={int(m):i for i,m in enumerate(tree.masks)}
    blocks=[None]*len(tasks);prefixes=[None]*len(tasks)
    def consume(ids,p,b):
        root=extract_block(tree,p,b,0,levels=2)
        shared={}
        for i in ids.tolist():
            h,actions=opening_prefix(tasks[i],root,us[i],d,k,policies)
            prefixes[i]=actions
            if h is None:
                blocks[i]=root
            else:
                if h not in shared:
                    suffix=extract_block(tree,p,b,h,index[h],levels=2)
                    shared[h]=CompactBlock({**root.records,**suffix.records})
                blocks[i]=shared[h]
    search.stream_opening(draws,4096,consume,values=False,log=lambda **kw:log(stage='a011_opening',**kw))
    assert all(block is not None for block in blocks)
    return dict(blocks=blocks,prefixes=prefixes,seeds=[t['seed'] for t in tasks])


@torch.no_grad()
def evaluate(tasks,policies,d,t,control,save,log,legacy=None,prepared=None,initial=None):
    started=time.perf_counter();device=d.device;k=t.shape[-1];h=len(d);n=len(tasks)
    us=np.stack([np.random.default_rng(task['seed']).random((k+1,2)) for task in tasks])
    names=[task_players(task) for task in tasks]
    a_ids=[i for i,pair in enumerate(names) if 'A011' in pair]
    blocks=[None]*n;expected={}
    if a_ids:
        assert legacy is not None
        if prepared is None:
            prepared=prepare_openings([tasks[i] for i in a_ids],us[a_ids],legacy,policies,log)
        assert prepared['seeds']==[tasks[i]['seed'] for i in a_ids]
        for j,i in enumerate(a_ids):blocks[i]=prepared['blocks'][j];expected[i]=prepared['prefixes'][j]
    joint=(d.double()/d.double().sum()).expand(n,-1,-1).clone()
    ranges=[d.new_full((n,h),1/h),d.new_full((n,h),1/h)]
    histories=[0]*n;actions=[[] for _ in tasks];alive=set(range(n))
    start_ply=0
    if initial is not None:
        assert legacy is None and len(initial)==n
        depths={int(row['history']).bit_count() for row in initial}
        assert len(depths)==1,'Conditional cohorts must start at a common public ply'
        start_ply=depths.pop()
        for i,row in enumerate(initial):
            histories[i]=int(row['history'])
            actions[i]=[a+1 for a in range(k) if histories[i]&(1<<a)]
            x,y=[row[key].to(device=device,dtype=torch.float64) for key in ('x','y')]
            z=d.double()*x[:,None]*y[None,:];mass=z.sum()
            assert bool(torch.isfinite(z).all() and mass>0)
            joint[i]=z/mass
    cv=torch.zeros(n,len(control.names),device=device,dtype=torch.float64)
    tracked=torch.tensor([r['seat'] for r in tasks],device=device)
    solve_seconds=control_seconds=0.
    for ply in range(start_ply,k+1):
        if not alive:break
        actor=ply%2;group=sorted(alive)
        if legacy is not None:
            missing=[i for i in group if i in expected and blocks[i].row(histories[i]) is None]
            for last in sorted({histories[i].bit_length()-1 for i in missing}):
                same=[i for i in missing if histories[i].bit_length()-1==last]
                cap=legacy.batch(last,actor)
                for begin in range(0,len(same),cap):
                    part=same[begin:begin+cap];ids=torch.tensor(part,device=device)
                    draws=torch.tensor([iterate_draw(us[i,ply,1],legacy.budget(last,4096)) for i in part],device=device)
                    log(stage='a011_later',ply=ply,last=last,batch=len(part),updates=legacy.budget(last,4096))
                    tick=time.perf_counter()
                    got=legacy.solve(last,actor,ranges[0][ids],ranges[1][ids],4096,draws,values=False)
                    tree=legacy.tree(last,actor)
                    for j,i in enumerate(part):
                        blocks[i]=extract_block(tree,got['sampled_policy'],got['belief_policy'],histories[i],local=j)
                    del got
                    legacy.clear();gc.collect();torch.cuda.empty_cache()
                    solve_seconds+=time.perf_counter()-tick
        ids=torch.tensor(group,device=device);actual=d.new_zeros((len(group),k+1,h))
        belief=torch.zeros_like(actual)
        # Deduplicate public queries, including expensive committed handoffs.
        for tag in sorted({names[i][actor] for i in group if names[i][actor]!='A011'}):
            members=[j for j,i in enumerate(group) if names[i][actor]==tag]
            hs=sorted({histories[group[j]] for j in members})
            log(stage='policy_queries',policy=tag,ply=ply,batch=len(hs),completed=n-len(alive),total=n)
            rows=policies[tag][actor].tensor_probabilities(hs,actor).transpose(1,2)
            lookup={hist:j for j,hist in enumerate(hs)}
            for j in members:actual[j]=rows[lookup[histories[group[j]]]]
        for j,i in enumerate(group):
            if i in expected:
                belief[j]=dense_record(blocks[i],histories[i],k,device,belief=True)
                if names[i][actor]=='A011':
                    actual[j]=dense_record(blocks[i],histories[i],k,device)
                    actual[j]/=actual[j].sum(0,keepdim=True)
        assert torch.isfinite(actual).all() and (actual>=0).all()
        assert torch.allclose(actual.sum(1),torch.ones_like(actual[:,0]),atol=2e-5,rtol=2e-5)
        last=torch.tensor([histories[i].bit_length()-1 for i in group],device=device)
        columns=torch.arange(k+1,device=device).expand(len(group),-1)
        legal=columns>last[:,None]+1;legal[:,0]=last>=0
        assert (actual.masked_select(~legal[:,:,None].expand_as(actual))==0).all()
        probs=action_marginal(joint[ids],actual,actor);probs/=probs.sum(-1,keepdim=True)
        uu=torch.tensor(us[group,ply,0],device=device)
        chosen=(uu[:,None]>=probs.cumsum(-1)).sum(-1).clamp_max(k)
        tick=time.perf_counter()
        # Bounded batches avoid allocating rollouts for an entire matrix cohort.
        for begin in range(0,len(group),16):
            sl=slice(begin,begin+16);ii=ids[sl]
            values=control.baselines([histories[i] for i in group[sl]],joint[ii],actual[sl],probs[sl],
                columns[sl],legal[sl],last[sl],actor,tracked[ii])
            cv[ii]+=action_correction(probs[sl],values,chosen[sl])
        control_seconds+=time.perf_counter()-tick
        like=actual[torch.arange(len(group),device=device),chosen]
        joint[ids]=condition_action(joint[ids],like.double(),actor)
        for j,i in enumerate(group):
            a=int(chosen[j]);actions[i].append(a)
            if i in expected and ply<2:
                assert a==expected[i][ply], 'One-pass opening extraction changed the public prefix'
            if not a:
                holds=t[:,:,int(last[j])].double();wins=holds if actor==1 else 1-holds
                p1=float((joint[i]*wins).sum());score=p1 if tasks[i]['seat']==0 else 1-p1
                correction=cv[i].cpu().tolist()
                record=dict(**tasks[i],score=score,controlled=score+correction[-1],
                    controls=correction,control_names=control.names,actions=actions[i],plies=ply+1)
                assert -1e-8<=score<=1+1e-8 and math.isfinite(record['controlled'])
                save(record);alive.remove(i);blocks[i]=None
            else:
                if i in expected:
                    ranges[actor][i:i+1]=valid_range(ranges[actor][i:i+1]*belief[j,a][None])
                histories[i]|=1<<(a-1)
        log(stage='cohort_progress',ply=ply,completed=n-len(alive),total=n,
            seconds=time.perf_counter()-started,control_seconds=control_seconds,solve_seconds=solve_seconds)
    assert not alive,'Increasing claim game failed to terminate'
    return dict(seconds=time.perf_counter()-started,control_seconds=control_seconds,
                solve_seconds=solve_seconds,games=n)
