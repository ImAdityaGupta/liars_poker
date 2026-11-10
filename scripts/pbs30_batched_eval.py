"""Vectorized live games against frozen neural policies or the sampled D1 attacker.

Private defender draws are independent of the attacker's particle population.
Every nonterminal two-action block still receives the same local search.
"""
import math,time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_evaluation import Population,D1,FrozenOpponent,EvaluationBudget,score_summary
from scripts.pbs30_runtime import Search


class EvaluationSearch(Search):
    """Do not iterate CFR at a forced CALL node; its policy/value is exact."""
    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if last!=self.t.shape[-1]-1:
            return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        tree=self.tree(last,actor);p=tree.uniform.expand(len(x),-1,-1)
        if values:
            v,_=tree.backup(p,tree.reaches(p,x,y))
            targets=tuple(v[s][:,0]/mass.clamp_min(1e-30)
                          for s,mass in enumerate((y@self.d.T,x@self.d)))
        else:targets=(torch.zeros_like(x),torch.zeros_like(y))
        return dict(sampled_policy=p.clone(),values=targets,
                    trace=p.repeat(updates,1,1) if trace else None)


class PackedTrees:
    def __init__(self,search):self.search=search;self.cache={}

    def get(self,last):
        if last not in self.cache:
            t=self.search.tree(last,0)
            self.cache[last]={k:getattr(t,k).cpu().numpy() for k in ('offsets','degrees','column','child')}
            self.cache[last]['e']=t.e
        return self.cache[last]

    def at(self,roots,nodes,k):
        n=len(roots);offset=np.zeros(n,dtype=np.int64);degree=offset.copy()
        columns=np.zeros((n,k+1),dtype=np.int64);edges=columns.copy();children=columns.copy()
        for last in np.unique(roots):
            ids=np.flatnonzero(roots==last);m=self.get(int(last));off=m['offsets'][nodes[ids]]
            offset[ids]=off;degree[ids]=m['degrees'][nodes[ids]]
            ix=np.minimum(off[:,None]+np.arange(k+1),m['e']-1)
            edges[ids]=ix;columns[ids]=m['column'][ix];children[ids]=m['child'][ix]
        return edges,columns,children,degree


def combined_scores(raw,opponent):
    seats=[score_summary(w) if w else None for w in raw];gap=None;ci=None
    if all(seats) and opponent=='d1':
        gap=100-sum(s['win_percent'] for s in seats);bounds=[]
        for w in raw:
            n=len(w);p=float(np.mean(w));z=2.2414027276;den=1+z*z/n
            mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
            bounds.append((100*(mid-rad),100*(mid+rad)))
        ci=[100-sum(b[1] for b in bounds),100-sum(b[0] for b in bounds)]
    return seats,gap,ci


@torch.no_grad()
def evaluate_batched(search,updates,particles,games,seconds,log,seed=90031,batch=256,opponent='d1',prune_dead=True):
    started=time.perf_counter();device=search.d.device;h=len(search.d);k=search.t.shape[-1]
    rng=np.random.default_rng(seed);generator=torch.Generator(device=device);generator.manual_seed(seed+70000001)
    d=search.d.double().cpu().numpy().ravel();d/=d.sum();truth=search.t.cpu().numpy()
    packed=PackedTrees(search);root=search.d.new_full((1,h),1/h);raw=[]
    opening=search.solve(-1,0,root,root,updates,values=False,trace=True)['trace']
    weights=torch.arange(1,updates+1,device=device,dtype=torch.float32)
    fixed=FrozenOpponent(opponent[5:],device) if opponent.startswith('path:') else None
    for defender in (0,1):
        seat_start=time.perf_counter();deadline=seat_start+seconds/2
        pop=Population(search,defender,updates,particles,seed+1709+defender,deadline,log,prune_dead=prune_dead)
        attacker=D1(pop);wins=[]
        def check():
            if time.perf_counter()>deadline:raise EvaluationBudget('Evaluation wall-time budget')
        try:
            for begin in range(0,games,batch):
                check();n=min(batch,games-begin);deals=rng.choice(h*h,n,p=d)
                hands=np.stack((deals//h,deals%h),1);hands_gpu=torch.tensor(hands,device=device)
                histories=np.zeros(n,dtype=np.int64);nodes=histories.copy();roots=np.full(n,-1,dtype=np.int64)
                xx=root.expand(n,-1).clone();yy=xx.clone();alive=np.arange(n);result=np.full(n,-1,dtype=np.int8)
                draws=torch.multinomial(weights,n,replacement=True,generator=generator)
                policy=opening[draws].clone()
                for ply in range(k+1):
                    if not len(alive):break
                    check();actor=ply%2;ids=torch.tensor(alive,device=device)
                    edges,columns,children,degree=packed.at(roots[alive],nodes[alive],k)
                    if actor==defender:
                        edge_tensor=torch.tensor(edges,device=device)
                        probs=policy[ids[:,None],edge_tensor,hands_gpu[ids,actor,None]]
                        probs*=torch.arange(k+1,device=device)[None]<torch.tensor(degree,device=device)[:,None]
                        chosen=torch.multinomial(probs,1,generator=generator).flatten().cpu().numpy()
                        cols=columns[np.arange(len(alive)),chosen]
                    elif opponent=='d1':
                        choices=attacker.choices(histories[alive].tolist())
                        cols=choices[np.arange(len(alive)),hands[alive,actor]]
                        chosen=np.argmax(columns==cols[:,None],axis=1)
                    else:
                        if fixed:
                            ps=fixed.probabilities(histories[alive].tolist(),actor)
                            probabilities=np.stack([p[hand] for p,hand in zip(ps,hands[alive,actor])])
                        elif opponent in ('call','uniform'):
                            probabilities=np.zeros((len(alive),k+1),dtype=np.float64)
                            for j,hid in enumerate(histories[alive]):
                                legal=([0] if hid else [])+list(range(int(hid).bit_length()+1,k+1))
                                probabilities[j,legal if opponent=='uniform' else [legal[0]]]=1
                        else:raise ValueError(opponent)
                        probabilities=probabilities.astype(np.float64);probabilities/=probabilities.sum(1,keepdims=True)
                        cols=np.minimum((rng.random(len(alive))[:,None]>probabilities.cumsum(1)).sum(1),k)
                        chosen=np.argmax(columns==cols[:,None],axis=1)
                    if np.any(chosen>=degree) or np.any(columns[np.arange(len(alive)),chosen]!=cols):
                        raise RuntimeError('Illegal batched evaluator action')
                    calls=cols==0
                    if calls.any():
                        done=alive[calls];last=np.array([int(v).bit_length()-1 for v in histories[done]])
                        assert (last>=0).all()
                        true=truth[hands[done,0],hands[done,1],last].astype(bool)
                        result[done]=(np.where(true,1-actor,actor)==defender)
                    raising=~calls;next_alive=alive[raising]
                    if not len(next_alive):alive=next_alive;continue
                    selected=edges[np.arange(len(alive)),chosen][raising]
                    target=torch.tensor(next_alive,device=device);edge=torch.tensor(selected,device=device)
                    if actor==0:xx[target]=valid_range(xx[target]*policy[target,edge])
                    else:yy[target]=valid_range(yy[target]*policy[target,edge])
                    nodes[next_alive]=children[np.arange(len(alive)),chosen][raising]
                    histories[next_alive]|=np.left_shift(np.int64(1),cols[raising]-1)
                    if ply%2==1:
                        lasts=np.array([int(v).bit_length()-1 for v in histories[next_alive]])
                        for last in np.unique(lasts):
                            check();group=next_alive[lasts==last];g=torch.tensor(group,device=device)
                            draws=torch.multinomial(weights,len(group),replacement=True,generator=generator)+1
                            new=search.solve(int(last),0,xx[g],yy[g],updates,draws,values=False)['sampled_policy']
                            policy[g,:new.shape[1]]=new;roots[group]=last;nodes[group]=0
                    alive=next_alive
                if (result<0).any():raise RuntimeError('Unterminated batched evaluation game')
                wins.extend(result.tolist());log(kind='evaluation_progress',defender=defender,particles=particles,
                    games=len(wins),target_games=games,win_percent=100*sum(wins)/len(wins),
                    ci95=score_summary(wins)['ci95'],wins=int(sum(wins)),
                    queried_histories=len(pop.probs),seconds=time.perf_counter()-started,opponent=opponent,
                    batch=batch,requested_particles=pop.requested_particles,skipped_particles=pop.skipped_particles)
        except EvaluationBudget as error:
            log(kind='evaluation_budget',defender=defender,reason=str(error),completed_games=len(wins))
        raw.append(wins)
    seats,gap,ci=combined_scores(raw,opponent)
    return dict(seats=seats,gap_percent=gap,gap_ci95=ci,particles=particles,updates=updates,
                seconds=time.perf_counter()-started,opponent=opponent,seed=seed,batch=batch,
                metric='fresh-randomness sampled D1 attack; NOT exact exploitability' if opponent=='d1' else 'fresh-randomness fixed-opponent wins')
