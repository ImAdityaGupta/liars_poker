"""Independent full-block scoring and compact opening-prefix storage."""
import copy
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_match_controls import action_correction
from scripts.pbs_d1_precision import reply_control
from scripts.pbs_general_block_response import Topology,observe_uniform,observe_gsg,budget,mode
from scripts.pbs_recursive_growth import FullHandRows
from scripts.pbs_gsg_eval import linear_draw


def initial(d,seat,seed):
    rng=np.random.default_rng(seed);x=torch.full((1,len(d)),1/len(d))
    return dict(seat=seat,seed=seed,rng=rng.bit_generator.state,history=0,x=x,y=x.clone(),
        joint=(d.double()/d.double().sum()).cpu()[None],done=False,controls=[0.,0.],blocks=0,actions=[],seconds=0.)


class TensorRows:
    def __init__(self,tree,p,b,mapping=None,d=None,t=None,x=None,y=None,raw_beliefs=False,topology=None):
        self.topo=topology or Topology(tree);self.last=tree.last;self.root=None;self.raw_beliefs=raw_beliefs
        if mapping is None:
            self.fetch=lambda edges:(p[:,edges],b[:,edges])
        else:
            pp=FullHandRows(tree,p,mapping,d,t,x,y);bb=FullHandRows(tree,b,mapping,d,t,x,y)
            self.fetch=lambda edges:(pp.rows(edges),bb.rows(edges))

    def at(self,root,history):
        node,_,boundary=self.topo.route(root,history)
        if boundary is not None:return None
        ee=self.topo.outgoing(node);p,b=self.fetch(ee)
        if self.raw_beliefs:
            total=b.sum(1,keepdim=True);b=torch.where(total>0,b/total.clamp_min(torch.finfo(b.dtype).tiny),torch.full_like(b,1/len(ee)))
        return self.topo.column[ee],p,b

    def remaining(self,root,history):
        mask=(history^root)>>(self.last+1);low=(1<<mask.bit_length())-1
        ids=[i for i,m in enumerate(self.topo.masks) if m&low==mask and self.topo.degree[i]]
        result={}
        # Copy only this trajectory's remaining opening subtree, never all T
        # policies or a million-edge tensor for each evaluation trajectory.
        for n in ids:
            ee=self.topo.outgoing(n);p,b=self.fetch(ee)
            if self.raw_beliefs:
                total=b.sum(1,keepdim=True);b=torch.where(total>0,b/total.clamp_min(torch.finfo(b.dtype).tiny),torch.full_like(b,1/len(ee)))
            h=root|(self.topo.masks[n]<<(self.last+1))
            result[h]=(self.topo.column[ee].copy(),p.cpu().clone(),b.cpu().clone())
        return result


class PacketRows(TensorRows):
    """Spilled CPU strategy: attacker queries never overlap solver workspaces."""
    def __init__(self,packet):
        self.topo=packet.topology;self.last=self.topo.last;self.root=None;self.raw_beliefs=packet.raw_beliefs
        assert packet.edges==tuple(range(self.topo.e))
        self.fetch=lambda edges:(packet.sampled[:,edges],packet.belief[:,edges])


@torch.no_grad()
def play(agent,attacker,state,rows=None,root=None,controls=None,stop_ply=None):
    state=copy.deepcopy(state);device=agent.d.device;seat=state['seat']
    history=state['history'];x,y,joint=(state[k].to(device) for k in ('x','y','joint'))
    rng=np.random.default_rng();rng.bit_generator.state=state['rng'];cv=np.array(state['controls'],float)
    if controls is not None and 'control_rng' in state:controls.generator.set_state(state['control_rng'])
    saved=state.get('remaining',{})
    while not state['done']:
        actor=history.bit_count()%2;last=history.bit_length()-1
        if last==agent.t.shape[-1]-1:
            wins=agent.t[:,:,last].double() if actor!=seat else 1-agent.t[:,:,last].double()
            state.update(done=True,score=float((joint[0]*wins).sum()),plies=history.bit_count()+1);break
        if stop_ply is not None and history.bit_count()>=stop_ply:
            state['remaining']=rows.remaining(root,history);break
        row=rows.at(root,history) if rows is not None else saved.get(history)
        if row is None:break
        cc,p,b=row;columns=torch.as_tensor(cc,device=device);p,b=p.to(device),b.to(device)
        if actor==seat:actual=p
        else:
            choice=torch.as_tensor(attacker.choices([history]),device=device)
            actual=(choice[:,None,:]==columns[None,:,None]).float()
        if not bool(torch.isfinite(actual).all() and (actual>=0).all() and (actual.sum(1)>0).all()):
            raise ValueError('Invalid deployed probability')
        actual=actual/actual.sum(1,keepdim=True)
        prob=action_marginal(joint,actual,actor);prob/=prob.sum(1,keepdim=True)
        selected=min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(),rng.random())),len(columns)-1)
        choice=torch.tensor([selected],device=device)
        if controls is not None:
            aa=actual.new_zeros(1,agent.t.shape[-1]+1,len(agent.d));aa[:,columns]=actual
            pp=joint.new_zeros(1,agent.t.shape[-1]+1);pp[:,columns]=prob
            cols=torch.arange(agent.t.shape[-1]+1,device=device)[None];legal=torch.zeros_like(cols,dtype=torch.bool);legal[:,columns]=True
            values=controls.baselines([history],joint,aa,pp,cols,legal,torch.tensor([last],device=device),actor,torch.tensor([seat],device=device))
            cv[0]+=float(action_correction(pp,values,columns[selected:selected+1])[0,0])
        value=reply_control(agent,attacker,history,seat,joint[0],actual[0],columns)
        cv[1]+=float(action_correction(prob,value[None],choice)[0,0])
        joint=condition_action(joint,actual[:,selected].double(),actor)
        action=int(columns[selected]);state['actions'].append(action)
        if action==0:
            wins=agent.t[:,:,last].double() if actor!=seat else 1-agent.t[:,:,last].double()
            state.update(done=True,score=float((joint[0]*wins).sum()),plies=history.bit_count()+1);break
        if actor==0:x=valid_range(x*b[:,selected])
        else:y=valid_range(y*b[:,selected])
        history|=1<<(action-1)
    state.update(history=history,x=x.cpu(),y=y.cpu(),joint=joint.cpu(),rng=rng.bit_generator.state,controls=cv.tolist())
    if controls is not None:state['control_rng']=controls.generator.get_state().cpu()
    if stop_ply is None:state.pop('remaining',None)
    return state


@torch.no_grad()
def finish(agent,attacker,state,controls=None,*,gsg=False,log=None,checkpoint=None):
    start=time.perf_counter();state=copy.deepcopy(state)
    if state.get('remaining') and not state['done']:
        state=play(agent,attacker,state,controls=controls)
        if checkpoint:checkpoint(state)
    while not state['done']:
        root=state['history'];last=root.bit_length()-1;actor=root.bit_count()%2
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
        draw=linear_draw(rng,budget(agent,last));state['rng']=rng.bit_generator.state
        x,y=state['x'].to(agent.d.device),state['y'].to(agent.d.device)
        if gsg:
            packet,_=observe_gsg(agent,root,x,y,torch.tensor([draw]),moments=False,log=log)
        else:
            packet=observe_uniform(agent,last,actor,x,y,torch.tensor([draw]),moments=False,log=log)
        rows=PacketRows(packet)
        state=play(agent,attacker,state,rows,root,controls);state['blocks']+=1
        if checkpoint:checkpoint(state)
        if log:log(kind='scoring_block_done',history=str(state['history']),done=state['done'],draw=draw,updates=budget(agent,last))
        del rows,packet
    state['seconds']+=time.perf_counter()-start
    if not -1e-12<=state['score']<=1+1e-12:raise ValueError('Invalid terminal score')
    return state
