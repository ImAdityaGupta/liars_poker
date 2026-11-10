"""Lazy hidden-policy D1 construction; scoring uses independent online defender seeds.

Finite particles approximate the attacker only. Defender play never uses their
seeds or exposes its private sampled strategy to the attacker.
"""
from collections import OrderedDict
import math,time
import numpy as np
import torch
from scripts.pbs18_core import normalize
from scripts.pbs18_value_v2 import valid_range


class EvaluationBudget(Exception):pass


def parent(hid):return hid^(1<<(hid.bit_length()-1))


class Population:
    def __init__(self,search,seat,updates=512,particles=128,seed=4107,deadline=float('inf'),log=None,prune_dead=True):
        self.search=search;self.seat=seat;self.updates=updates;self.particles=particles;self.seed=seed
        self.deadline=deadline;self.h=len(search.d);self.k=search.t.shape[-1]
        self.log=log or (lambda **kw:None)
        self.prune_dead=prune_dead;self.requested_particles=0;self.skipped_particles=0
        uniform=torch.full((particles,self.h),1/self.h)
        self.states={0:(uniform,uniform.clone(),torch.ones_like(uniform,dtype=torch.float64))}
        self.blocks=OrderedDict();self.probs={};self.bytes=0;self.solved=0

    def check(self):
        if time.perf_counter()>self.deadline:raise EvaluationBudget('Evaluation wall-time budget')
        if len(self.states)>30000:raise EvaluationBudget('Evaluation history-cache budget')

    def blockroot(self,hid):return hid if hid.bit_count()%2==0 else parent(hid)

    def node(self,hid):
        root=self.blockroot(hid);tree=self.search.tree(root.bit_length()-1,root.bit_count()%2)
        if hid==root:return tree,0
        claim=hid.bit_length()-1
        return tree,tree.masks.index(1<<(claim-tree.last-1))

    def block_batch(self,roots):
        roots=list(dict.fromkeys(roots));needed=[h for h in roots if h not in self.blocks]
        for last in sorted(set(h.bit_length()-1 for h in needed)):
            group=[h for h in needed if h.bit_length()-1==last];self.check()
            if last==-1:
                x=self.search.d.new_full((1,self.h),1/self.h)
                result=self.search.solve(-1,0,x,x,self.updates,values=False,trace=True)
                rng=np.random.default_rng(self.seed)
                draws=rng.choice(self.updates,size=self.particles,p=np.arange(1,self.updates+1)/(self.updates*(self.updates+1)/2))
                pieces=[(0,result['trace'][torch.as_tensor(draws,device=x.device)].cpu())]
            else:
                xs=torch.cat([self.states[h][0] for h in group]).to(self.search.d.device)
                ys=torch.cat([self.states[h][1] for h in group]).to(self.search.d.device)
                draws=np.concatenate([np.random.default_rng(self.seed+1000003*h).choice(np.arange(1,self.updates+1),
                    size=self.particles,p=np.arange(1,self.updates+1)/(self.updates*(self.updates+1)/2)) for h in group])
                alive=torch.cat([self.states[h][2].any(1) for h in group]) if self.prune_dead else torch.ones(len(xs),dtype=torch.bool)
                live=alive.nonzero().flatten();self.requested_particles+=len(xs);self.skipped_particles+=len(xs)-len(live)
                tree=self.search.tree(last,0)
                policies=torch.zeros((len(xs),tree.e,tree.h),dtype=xs.dtype)
                # A particle with zero defender own reach for EVERY hand has
                # no contribution to any future mixture. Keep its slot so
                # seed identities and RNG draws remain aligned.
                if len(live):
                    ids=live.to(xs.device)
                    result=self.search.solve(last,0,xs[ids],ys[ids],self.updates,torch.tensor(draws,device=xs.device)[ids],values=False)
                    policies[live]=result['sampled_policy'].cpu()
                pieces=[(h,p) for h,p in zip(group,policies.split(self.particles))]
            for h,p in pieces:
                self.blocks[h]=p.clone();self.bytes+=p.numel()*p.element_size();self.solved+=1
            self.log(kind='attacker_queries',defender=self.seat,last=last,public_roots=len(group),
                     solved_roots=self.solved,particles=self.particles,
                     duplicate_belief_rows_reused=self.search.deduplicated_rows,
                     requested_particles=self.requested_particles,skipped_particles=self.skipped_particles)
            # Keep requested group during this operation. Others may be rebuilt deterministically.
            for h in list(self.blocks):
                if self.bytes<=768*2**20:break
                if h not in roots:
                    p=self.blocks.pop(h);self.bytes-=p.numel()*p.element_size()

    def node_policy(self,hid):
        root=self.blockroot(hid);self.block_batch([root]);tree,node=self.node(hid)
        start=int(tree.offsets[node]);n=int(tree.degrees[node])
        return self.blocks[root][:,start:start+n],tree.column[start:start+n].cpu()

    def ensure(self,histories):
        required=set(histories)
        for h in list(required):
            while h:
                h=parent(h);required.add(h)
        for depth in range(max((h.bit_count() for h in required),default=0)+1):
            new=[h for h in required if h.bit_count()==depth and h not in self.states]
            # All parents at the previous level are ready. Fuse same-shape block searches.
            self.block_batch([self.blockroot(parent(h)) for h in new])
            for h in new:
                prev=parent(h);pi,cols=self.node_policy(prev);a=h.bit_length()
                selected=pi[:,int((cols==a).nonzero()[0])]
                x,y,own=self.states[prev];actor=prev.bit_count()%2
                xx=valid_range(x*selected) if actor==0 else x
                yy=valid_range(y*selected) if actor==1 else y
                oo=own*selected.double() if actor==self.seat else own
                # Common scaling preserves both hand and seed ratios.
                oo=oo/oo.max().clamp_min(1e-300)
                self.states[h]=(xx,yy,oo);self.check()
        query=[h for h in histories if h not in self.probs]
        self.block_batch([self.blockroot(h) for h in query])
        for h in query:
            pi,cols=self.node_policy(h);own=self.states[h][2]
            numerator=(pi.double()*own[:,None]).sum(0)
            denominator=own.sum(0)
            mixed=torch.where(denominator[None]>0,numerator/denominator.clamp_min(1e-300),
                              torch.full_like(numerator,1/pi.shape[1]))
            out=torch.zeros(self.h,self.k+1,dtype=torch.float64);out[:,cols]=mixed.T
            self.probs[h]=out.numpy()


class D1:
    def __init__(self,population):
        self.population=population;self.d=population.search.d.cpu().numpy().astype(np.float64)
        self.truth=population.search.t.cpu().numpy();self.cache={}

    def choices(self,histories):
        missing=list(dict.fromkeys(h for h in histories if h not in self.cache))
        queries=[h|(1<<a) for h in missing for a in range(h.bit_length(),self.truth.shape[-1])]
        self.population.ensure(list(dict.fromkeys(missing+queries)))
        for h in missing:
            last=h.bit_length()-1;reach=self.population.states[h][2].mean(0).numpy()
            mass=self.d*reach[None];den=mass.sum(1);mass/=np.maximum(den[:,None],1e-300)
            q=np.full((len(self.d),self.truth.shape[-1]+1),-np.inf)
            if last>=0:q[:,0]=(mass*(1-self.truth[:,:,last])).sum(1)
            for a in range(last+1,self.truth.shape[-1]):
                p=self.population.probs[h|(1<<a)]
                win=p[:,0][None]*self.truth[:,:,a]+np.einsum('yb,hyb->hy',p[:,1:],1-self.truth)
                q[:,a+1]=(mass*win).sum(1)
            self.cache[h]=q.argmax(1)
        return np.stack([self.cache[h] for h in histories])


def score_summary(wins):
    n=len(wins);p=float(np.mean(wins));z=1.96;den=1+z*z/n
    mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return dict(games=n,win_percent=100*p,ci95=[100*(mid-rad),100*(mid+rad)])


class FrozenOpponent:
    def __init__(self,path,device):
        from liars_poker.serialization import load_policy
        from liars_poker.core import possible_starting_hands
        self.policy,self.spec=load_policy(path);self.hands=list(possible_starting_hands(self.spec));self.cache={}
        self.policy.device=device
        for pid in (0,1):self.policy._model(pid).to(device).eval()

    @torch.no_grad()
    def probabilities(self,histories,actor):
        missing=list(dict.fromkeys(h for h in histories if h not in self.cache))
        if missing:
            encoded=np.concatenate([self.policy.encoder.encode_hands(self.hands,tuple(i for i in range(30) if h>>i&1)) for h in missing])
            logits=self.policy._model(actor)(torch.from_numpy(encoded).to(self.policy.device)).reshape(len(missing),len(self.hands),31)
            for i,h in enumerate(missing):
                cols=([0] if h else [])+list(range(h.bit_length()+1,31))
                p=torch.zeros_like(logits[i]);p[:,cols]=torch.softmax(logits[i][:,cols],1);self.cache[h]=p.cpu().numpy()
        return [self.cache[h] for h in histories]


@torch.no_grad()
def evaluate(search,updates,particles,games,seconds,log,seed=90031,batch=64,opponent='d1'):
    started=time.perf_counter();deadline=started+seconds;device=search.d.device;h=len(search.d);k=search.t.shape[-1]
    all_scores=[];raw=[];rng=np.random.default_rng(seed)
    fixed=FrozenOpponent(opponent[5:],device) if opponent.startswith('path:') else None
    # Independent RNG for actual defender choices; attacker uses deterministic private population above.
    generator=torch.Generator(device=device);generator.manual_seed(seed+70000001)
    root=search.d.new_full((1,h),1/h)
    opening=search.solve(-1,0,root,root,updates,values=False,trace=True)['trace']
    weights=torch.arange(1,updates+1,device=device,dtype=torch.float32)
    for defender in (0,1):
        seat_deadline=started+seconds*(defender+1)/2
        pop=Population(search,defender,updates,particles,seed+1709+defender,seat_deadline,log)
        attacker=D1(pop);wins=[]
        try:
            for begin in range(0,games,batch):
                pop.check();n=min(batch,games-begin)
                deals=rng.choice(h*h,n,p=(search.d.cpu().numpy().astype(np.float64).ravel()/float(search.d.double().sum())))
                hands=np.stack((deals//h,deals%h),1)
                histories=[0]*n;xx=root.expand(n,-1).clone();yy=xx.clone();nodes=[0]*n;last_roots=[-1]*n
                draw=torch.multinomial(weights,n,replacement=True,generator=generator)
                policies=[p for p in opening[draw]];alive=list(range(n));result=[None]*n
                for ply in range(k+1):
                    if not alive:break
                    actor=ply%2;cols_selected={}
                    if actor!=defender:
                        if opponent=='d1':choices=attacker.choices([histories[i] for i in alive])
                        else:choices=None
                        fixed_probs=fixed.probabilities([histories[i] for i in alive],actor) if fixed else None
                        for j,i in enumerate(alive):
                            if choices is not None:col=int(choices[j,hands[i,actor]])
                            elif fixed_probs is not None:
                                probs=fixed_probs[j][hands[i,actor]].astype(np.float64);probs/=probs.sum();col=int(rng.choice(k+1,p=probs))
                            elif opponent=='call':col=0 if histories[i] else 1
                            elif opponent=='uniform':col=int(rng.choice(([0] if histories[i] else [])+list(range(histories[i].bit_length()+1,k+1))))
                            else:raise ValueError(opponent)
                            cols_selected[i]=col
                    else:
                        for i in alive:
                            tree=search.tree(last_roots[i],0);node=nodes[i];off=int(tree.offsets[node]);degree=int(tree.degrees[node])
                            probs=policies[i][off:off+degree,hands[i,defender]]
                            action=int(torch.multinomial(probs,1,generator=generator))
                            cols_selected[i]=int(tree.column[off+action])
                    next_alive=[];need=[]
                    for i in alive:
                        col=cols_selected[i];last=histories[i].bit_length()-1
                        if col==0:
                            assert last>=0
                            true=bool(search.t[hands[i,0],hands[i,1],last])
                            winner=1-actor if true else actor;result[i]=int(winner==defender);continue
                        tree=search.tree(last_roots[i],0);off=int(tree.offsets[nodes[i]]);degree=int(tree.degrees[nodes[i]])
                        local=int((tree.column[off:off+degree]==col).nonzero()[0]);edge=off+local
                        if actor==0:xx[i]=valid_range((xx[i]*policies[i][edge])[None])[0]
                        else:yy[i]=valid_range((yy[i]*policies[i][edge])[None])[0]
                        nodes[i]=int(tree.child[edge]);histories[i]|=1<<(col-1);next_alive.append(i)
                        if ply%2==1:need.append(i)
                    for last in sorted(set(histories[i].bit_length()-1 for i in need)):
                        ix=[i for i in need if histories[i].bit_length()-1==last];pop.check()
                        draws=torch.multinomial(weights,len(ix),replacement=True,generator=generator)+1
                        new=search.solve(last,0,xx[ix],yy[ix],updates,draws,values=False)['sampled_policy']
                        for j,i in enumerate(ix):policies[i]=new[j];last_roots[i]=last;nodes[i]=0
                    alive=next_alive
                if any(v is None for v in result):raise RuntimeError('Unterminated evaluation game')
                wins.extend(result);log(kind='evaluation_progress',defender=defender,particles=particles,
                    games=len(wins),target_games=games,win_percent=100*sum(wins)/len(wins),
                    queried_histories=len(pop.probs),seconds=time.perf_counter()-started,opponent=opponent)
        except EvaluationBudget as error:
            log(kind='evaluation_budget',defender=defender,reason=str(error),completed_games=len(wins))
        all_scores.append(score_summary(wins) if wins else None);raw.append(wins)
    gap=None;ci=None
    if all(all_scores) and opponent=='d1':
        gap=100-sum(s['win_percent'] for s in all_scores)
        # Two 97.5% Wilson intervals give a conservative joint 95% interval,
        # including all-win/all-loss batches where a normal SE would be zero.
        bounds=[]
        for w in raw:
            n=len(w);p=float(np.mean(w));z=2.2414027276;den=1+z*z/n
            mid=(p+z*z/(2*n))/den;rad=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
            bounds.append((100*(mid-rad),100*(mid+rad)))
        ci=[100-sum(b[1] for b in bounds),100-sum(b[0] for b in bounds)]
    return dict(seats=all_scores,gap_percent=gap,gap_ci95=ci,particles=particles,updates=updates,
                seconds=time.perf_counter()-started,opponent=opponent,seed=seed,
                metric='fresh-randomness sampled D1 attack; NOT exact exploitability' if opponent=='d1' else 'fresh-randomness fixed-opponent wins')
