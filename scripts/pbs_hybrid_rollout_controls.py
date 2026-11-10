"""Auxiliary hybrid-vs-hybrid rollouts for unbiased action control variates.

Separate RNG from actual play. Sample pairs from the actual joint posterior
AFTER each candidate action. The rollout knows both hands for scoring, but
each policy receives only its own hand and the public history. All rollout
counts share nested samples; no research search or network is changed.
"""
import time
import numpy as np
import torch


def sample_action_pairs(joint, actual, probabilities, rows, actions, actor, uniforms):
    """Conditional pairs, without expanding a [actions,h,h] tensor.

uniforms: [len(rows), samples, 2]. Opponent conditional distribution given
the acting hand is unchanged by its action. This retains all blockers.
"""
    marginal=joint.sum(2 if actor==0 else 1)
    acting=marginal[rows]*actual[rows,actions].double()
    cdf=(acting/acting.sum(1,keepdim=True).clamp_min(1e-300)).cumsum(1)
    hand=torch.searchsorted(cdf.contiguous(),uniforms[:,:,0].contiguous()).clamp_max(joint.shape[1]-1)
    if actor==0:conditional=joint[rows[:,None],hand,:]
    else:conditional=joint.transpose(1,2)[rows[:,None],hand,:]
    conditional=conditional/conditional.sum(2,keepdim=True).clamp_min(1e-300)
    other=torch.searchsorted(conditional.cumsum(2).contiguous(),uniforms[:,:,1,None].contiguous()).squeeze(-1).clamp_max(joint.shape[1]-1)
    return (hand,other) if actor==0 else (other,hand)


class HybridRolloutControls:
    def __init__(self,opponent,truth,counts=(4,16,64),seed=8111091,action_chunk=256,inference_rows=16384,capture=False):
        self.opponent=opponent;self.truth=truth;self.device=truth.device;self.k=truth.shape[-1]
        self.counts=tuple(sorted(set(counts)));assert self.counts and self.counts[0]>0
        self.names=[f'hybrid_rollout_{n}' for n in self.counts]
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        self.action_chunk=action_chunk;self.inference_rows=inference_rows;self.capture=capture;self.panels={}
        self.seconds=self.sample_seconds=self.rollout_seconds=0.;self.calls=self.action_roots=self.trajectories=self.inference_count=0

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def rollout(self,bits,last,x,y,actor,uniforms):
        """All trajectories begin after a forced raise; returns P1 wins."""
        n=len(x);result=torch.empty(n,device=self.device);alive=torch.arange(n,device=self.device)
        cols=torch.arange(self.k,device=self.device)
        for step in range(self.k):
            if not len(alive):break
            choices=[]
            for ids in alive.split(self.inference_rows):
                hands=x[ids] if actor==0 else y[ids]
                features=torch.cat((self.opponent.features[hands],bits[ids]),1)
                logits=self.opponent.models[actor](features)
                logits[:,1:].masked_fill_(cols[None]<=last[ids,None],-torch.inf)
                p=torch.softmax(logits,1);cdf=p.cumsum(1)
                chosen=(uniforms[ids,step,None]>=cdf).sum(1).clamp_max(self.k)
                choices.append(chosen);self.inference_count+=len(ids)
            a=torch.cat(choices);done=a==0;ids=alive[done]
            holds=self.truth[x[ids],y[ids],last[ids]]
            result[ids]=holds if actor==1 else 1-holds
            alive=alive[~done];raise_to=a[~done]-1
            bits[alive,raise_to]=1;last[alive]=raise_to;actor=1-actor
        assert len(alive)==0,'Legal increasing-claim game must terminate'
        return result

    @torch.no_grad()
    def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
        self.sync();begin=time.perf_counter();n,a,h=actual.shape;m=max(self.counts)
        result=torch.zeros((n,a,len(self.counts)),device=self.device,dtype=torch.float64)
        # Exact CALL conditional on the ACTUAL acting player's CALL likelihood.
        has=(last>=0).nonzero().flatten()
        if len(has):
            holds=self.truth[:,:,last[has]].permute(2,0,1).double()
            wins=torch.where((defender[has]!=actor)[:,None,None],holds,1-holds)
            likelihood=actual[has,0].double()
            weighted=joint[has]*(likelihood[:,:,None] if actor==0 else likelihood[:,None,:])
            v=(weighted*wins).sum((1,2))/probabilities[has,0].clamp_min(1e-300)
            result[has,0]=v[:,None]
        if self.capture:
            group='opening' if int(last.min())<0 else ('early' if int(last.min())<23 else 'middle' if int(last.min())<46 else 'late')
            if group not in self.panels:
                take=min(n,4)
                self.panels[group]=dict(histories=histories[:take],joint=joint[:take].cpu(),actual=actual[:take].cpu(),
                    probabilities=probabilities[:take].cpu(),columns=columns[:take].cpu(),legal=legal[:take].cpu(),
                    last=last[:take].cpu(),actor=actor,defender=defender[:take].cpu())
        row,col=(legal&(columns>0)&(probabilities>1e-15)).nonzero(as_tuple=True)
        # Common pair quantiles across actions within a position; separate from play.
        pair_u=torch.rand((n,m,2),generator=self.generator,device=self.device,dtype=torch.float64)
        bits=torch.tensor(np.array([[(int(v)>>j)&1 for j in range(self.k)] for v in histories],np.float32),device=self.device)
        self.calls+=1;self.action_roots+=len(row);self.trajectories+=len(row)*m
        for rr,cc in zip(row.split(self.action_chunk),col.split(self.action_chunk)):
            self.sync();tick=time.perf_counter()
            x,y=sample_action_pairs(joint,actual,probabilities,rr,cc,actor,pair_u[rr])
            raised=columns[rr,cc]-1
            hh=bits[rr].repeat_interleave(m,0);ll=raised.repeat_interleave(m)
            hh[torch.arange(len(hh),device=self.device),ll]=1
            # Preallocate once per chunk; compaction never allocates random tensors.
            us=torch.rand((len(hh),self.k),generator=self.generator,device=self.device)
            self.sync();self.sample_seconds+=time.perf_counter()-tick;tick=time.perf_counter()
            value=self.rollout(hh,ll.clone(),x.flatten(),y.flatten(),1-actor,us).reshape(-1,m)
            value=torch.where((defender[rr]==0)[:,None],value,1-value)
            sums=value.double().cumsum(1)
            result[rr,cc]=torch.stack([sums[:,count-1]/count for count in self.counts],1)
            self.sync();self.rollout_seconds+=time.perf_counter()-tick
        self.sync();self.seconds+=time.perf_counter()-begin
        return result

    def stats(self):
        return dict(seconds=self.seconds,sample_seconds=self.sample_seconds,rollout_seconds=self.rollout_seconds,
            calls=self.calls,action_roots=self.action_roots,trajectories=self.trajectories,inference_rows=self.inference_count,
            counts=list(self.counts),action_chunk=self.action_chunk,inference_chunk=self.inference_rows)
