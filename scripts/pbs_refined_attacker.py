"""Pure two-stage attacker: cheap all-action sketch, target-specific shortlist.

Only public history and each player's public model enter construction. The
shortlist unions candidates across *reachable attacker hands*, determined by
the attacker's own prior pure actions. No scoring joint or private draw is used.
"""
import gc
import time
import numpy as np
import torch
from scripts.pbs_general_block_response import observe_gsg,observe_uniform,clear
from scripts.pbs_gsg_search import GSGSearch
from scripts.pbs_matrix_extension import make_agent


class RefinedAttack:
    def __init__(self,fallback,tag,counts,top=4,updates=64,log=None,beliefs=None,particle_ids=None,query_batch=1):
        self.fallback=fallback;self.population=fallback.population
        self.tag,self.top,self.updates=tag,top,updates
        self.beliefs=beliefs
        self.particle_ids=list(range(8)) if particle_ids is None else list(particle_ids)
        self.query_batch=query_batch
        assert query_batch>=1 and (tag!='GSG' or query_batch==1)
        self.cache={};self.q={};self.records=[];self.log=log or (lambda **kw:None)
        pop=self.population;d,t=pop.search.d,pop.search.t
        if tag=='GSG':
            self.model=GSGSearch(d,t,growth_ratio=0,passes=0)
            if updates:self.model.updates=updates
        else:
            self.model=make_agent(tag,d,t,counts,{'H152':'artifacts/reference_hybrid152k/average_policy'})
            # This separate query model deliberately uses a small budget.
            # observe_uniform calls this wrapper budget and its engine directly.
            if updates:self.model.budget=lambda last,unused:updates

    def own_support(self,h):
        support=np.ones(self.population.h,bool);prefix=0
        for ply,a in enumerate(i for i in range(h.bit_length()) if h>>i&1):
            if ply%2!=self.population.seat:support &= self.choices([prefix])[0]==a+1
            prefix|=1<<a
        return support

    @torch.no_grad()
    def choices(self,histories):
        for h in dict.fromkeys(map(int,histories)):
            if h in self.cache:continue
            base=self.fallback.choices([h])[0]
            # First uncertain P1 continuation is the important initial scope.
            if self.population.seat!=0 or h.bit_count()!=3:
                self.cache[h]=base;continue
            own=self.own_support(h);sq=self.fallback.q[h]
            if not own.any():self.cache[h]=base;continue
            selected=np.unique(np.concatenate(([0],np.argsort(sq[own],axis=1)[:,-self.top:].reshape(-1))))
            selected=selected[np.isfinite(sq[own][:,selected]).any(0)]
            pop=self.population;d,t=pop.search.d,pop.search.t
            mass=d.double()*torch.as_tensor(pop.reaches[h],device=d.device)[None];mass/=mass.sum(1,keepdim=True).clamp_min(1e-300)
            q=np.full_like(sq,-np.inf);q[:,0]=sq[:,0]
            start=time.perf_counter();solves=0
            for column in selected:
                if column==0:continue
                root=h|(1<<(int(column)-1));node,path,boundary=pop.topology.route(0,root)
                if boundary is None or int(column)==t.shape[-1]:
                    q[:,column]=sq[:,column];continue
                if boundary!=root:
                    q[:,column]=sq[:,column];continue
                edges=list(range(t.shape[-1]-root.bit_length()+1))
                if self.beliefs is None:
                    x,y=pop.suffix.ranges(root)
                    parts=[dict(x=x,y=y,own=torch.ones(len(d)))]
                else:
                    parts=[self.beliefs[root,i] for i in self.particle_ids]
                numerator=t.new_zeros(len(d),t.shape[-1]+1,dtype=torch.float64)
                denominator=t.new_zeros(len(d),dtype=torch.float64)
                for begin in range(0,len(parts),self.query_batch):
                    group=parts[begin:begin+self.query_batch]
                    x=torch.cat([part['x'] for part in group]);y=torch.cat([part['y'] for part in group])
                    if self.tag=='GSG':packet,_=observe_gsg(self.model,root,x,y,torch.empty(0,dtype=torch.long),edges,extensions=[])
                    else:packet=observe_uniform(self.model,root.bit_length()-1,0,x,y,torch.empty(0,dtype=torch.long),edges,
                        inverse=torch.arange(len(group)) if len(group)>1 else None)
                    for i,part in enumerate(group):
                        pp=t.new_zeros(len(d),t.shape[-1]+1,dtype=torch.float64)
                        values=packet.mean[i].T.double().to(d.device)
                        pp[:,packet.topology.column[edges]]=values/values.sum(1,keepdim=True).clamp_min(1e-300)
                        pp[values.sum(1)==0,0]=1
                        weight=part['own'].flatten().to(d.device).double()
                        numerator.add_(pp*weight[:,None]);denominator.add_(weight)
                    clear(self.model);del packet
                p=numerator/denominator[:,None].clamp_min(1e-300);p[denominator==0,0]=1
                payoff=p[None,:,0]*t[:,:,column-1]+torch.einsum('yb,xyb->xy',p[:,1:],1-t.double())
                q[:,column]=(mass*payoff).sum(1).cpu().numpy();solves+=1
                self.log(kind='candidate_refined',history=str(h),column=int(column),completed=solves,candidates=len(selected)-1)
                clear(self.model);gc.collect();torch.cuda.empty_cache()
            choice=q.argmax(1);choice[~own]=base[~own]
            self.cache[h]=choice;self.q[h]=q
            row=dict(history=str(h),reachable_hands=int(own.sum()),candidates=selected.tolist(),solves=solves,particles=len(self.particle_ids) if self.beliefs is not None else 1,query_batch=self.query_batch,seconds=time.perf_counter()-start,choices_by_hand=choice.tolist())
            self.records.append(row);self.log(kind='refined_decision_complete',**{k:v for k,v in row.items() if k!='choices_by_hand'})
        return np.stack([self.cache[h] for h in histories])
