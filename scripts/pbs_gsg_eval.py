"""Stream whole variable-depth opening blocks; exact-hand public-path scoring.

The scorer's true joint distribution is never passed to search or an opponent.
Each player-facing solve sees only its own carried public belief factors.
"""
import copy
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal,condition_action
from scripts.pbs_match_controls import action_correction
from scripts.pbs_recursive_growth import FullHandRows


def linear_draw(rng,updates):
    weights=np.arange(1,updates+1,dtype=float)
    return int(np.searchsorted(np.cumsum(weights/weights.sum()),rng.random()))+1


def initial_state(d,seat,seed,updates):
    rng=np.random.default_rng(seed);draw=linear_draw(rng,updates)
    x=torch.ones(1,len(d),dtype=d.dtype)/len(d)
    return dict(done=False,history=0,x=x,y=x.clone(),joint=(d.double()/d.double().sum()).cpu()[None],
        seat=seat,seed=seed,rng=rng.bit_generator.state,opening_draw=draw,
        controls=[0.],blocks=0,block_metrics=[],plies=0)


class FixedOpponent:
    def __init__(self,hybrid=None,attacker=None):
        self.hybrid,self.attacker=hybrid,attacker

    def probabilities(self,history,actor,columns,device):
        if self.attacker is not None:
            choices=torch.as_tensor(self.attacker.choices([history]),device=device)
            return (choices[:,None,:]==columns[None,:,None]).float()
        return self.hybrid.tensor_probabilities([history],actor).transpose(1,2)[:,columns]


class BlockRows:
    def __init__(self,tree,p,b,mapping,d,t,x,y,raw_beliefs=False):
        self.tree=tree;self.raw_beliefs=raw_beliefs
        self.p=FullHandRows(tree,p,mapping,d,t,x,y)
        self.b=FullHandRows(tree,b,mapping,d,t,x,y)
        self.offset=tree.offsets.cpu().tolist();self.degree=tree.degrees.cpu().tolist()
        self.children=tree.child.cpu().tolist();self.columns=tree.column.cpu().tolist()

    def rows(self,node):
        start=self.offset[node];n=self.degree[node]
        edges=torch.arange(start,start+n,device=self.tree.device)
        p=self.p.rows(edges);b=self.b.rows(edges)
        if self.raw_beliefs:
            mass=b.sum(1,keepdim=True)
            b=torch.where(mass>0,b/mass.clamp_min(torch.finfo(b.dtype).tiny),torch.full_like(b,1/n))
        return self.tree.column[start:start+n],p,b


@torch.no_grad()
def play_block(d,t,rows,opponent,state,controls=None):
    state=copy.deepcopy(state);device=d.device;seat=state['seat'];history=state['history']
    x,y,joint=(state[k].to(device) for k in ('x','y','joint'))
    rng=np.random.default_rng();rng.bit_generator.state=state['rng']
    cv=np.asarray(state['controls'],dtype=float);node=0;actions=[]
    while True:
        actor=history.bit_count()%2;last=history.bit_length()-1
        if last==t.shape[-1]-1:
            wins=t[:,:,-1].double() if actor!=seat else 1-t[:,:,-1].double()
            state.update(done=True,score=float((joint[0]*wins).sum()),plies=history.bit_count()+1)
            break
        if rows.degree[node]==0:break
        columns,p,b=rows.rows(node)
        actual=p if actor==seat else opponent.probabilities(history,actor,columns,device)
        if not bool(torch.isfinite(actual).all() and (actual>=0).all() and (actual.sum(1)>0).all()):
            raise ValueError('Illegal/nonfinite action distribution')
        actual=actual/actual.sum(1,keepdim=True)
        probs=action_marginal(joint,actual,actor);probs/=probs.sum(1,keepdim=True)
        choice=min(int(np.searchsorted(probs[0].cpu().numpy().cumsum(),rng.random())),len(columns)-1)
        if controls is not None:
            # Existing rollout controls index CALL at column zero. Expand the
            # root's no-CALL row to the canonical [CALL, claims...] convention.
            aa=d.new_zeros(1,t.shape[-1]+1,len(d));aa[:,columns]=actual
            pp=joint.new_zeros(1,t.shape[-1]+1);pp[:,columns]=probs
            cc=torch.arange(t.shape[-1]+1,device=device)[None]
            legal=torch.zeros_like(cc,dtype=torch.bool);legal[:,columns]=True
            vals=controls.baselines([history],joint,aa,pp,cc,legal,
                torch.tensor([last],device=device),actor,torch.tensor([seat],device=device))
            cv+=action_correction(pp,vals,columns[choice:choice+1])[0].cpu().numpy()
        joint=condition_action(joint,actual[:,choice].double(),actor)
        action=int(columns[choice]);actions.append(action)
        if action==0:
            wins=t[:,:,last].double() if actor!=seat else 1-t[:,:,last].double()
            state.update(done=True,score=float((joint[0]*wins).sum()),plies=history.bit_count()+1)
            break
        if actor==0:x=valid_range(x*b[:,choice])
        else:y=valid_range(y*b[:,choice])
        history|=1<<(action-1)
        node=rows.children[rows.offset[node]+choice]
        assert node>=0,'Raise unexpectedly terminal'
    state.update(history=history,x=x.cpu(),y=y.cpu(),joint=joint.cpu(),rng=rng.bit_generator.state,
        controls=cv.tolist(),blocks=state['blocks']+1)
    if controls is not None:state['control_rng']=controls.generator.get_state().cpu()
    state.setdefault('actions',[]).extend(actions)
    return state


@torch.no_grad()
def finish_game(search,opponent,state,updates,controls=None,log=None,checkpoint=None):
    state=copy.deepcopy(state)
    if controls is not None and 'control_rng' in state:controls.generator.set_state(state['control_rng'])
    while not state['done']:
        history=state['history'];last=history.bit_length()-1;actor=history.bit_count()%2
        assert actor==0,'Even block boundary required'
        rng=np.random.default_rng();rng.bit_generator.state=state['rng']
        draw=linear_draw(rng,updates);state['rng']=rng.bit_generator.state
        x,y=(state[k].to(search.d.device) for k in ('x','y'))
        got=search.sampled_block(last,actor,x,y,updates,draw)
        rows=BlockRows(got['tree'],got['policy'],got['belief'],got['mapping'],search.d,search.t,x,y)
        state=play_block(search.d,search.t,rows,opponent,state,controls)
        # Preserve compact provenance, not all per-block topologies/strategies.
        metrics={k:v for k,v in got['metrics'].items() if k!='extensions'}
        state['block_metrics'].append(dict(draw=draw,canonical_updates=updates,**metrics))
        if checkpoint:checkpoint(state)
        if log:log(kind='block_complete',plies=state['history'].bit_count(),done=state['done'],edges=metrics['edges'])
        del rows,got
    return state
