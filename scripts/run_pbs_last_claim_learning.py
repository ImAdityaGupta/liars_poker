"""Finite exact-DAG self-play screen. No evaluation opponent is trained on."""
import argparse,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from types import SimpleNamespace
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_last_claim_game import LastClaimGame,TwoClaimGame,LastClaimPolicy,CompactPolicyMixture
from scripts.pbs_sog_evaluation import play
from scripts.pbs_sog_stable_d1 import StableActualD1 as ActualD1
from scripts.run_pbs_sog import atomic,stats
OUT=Path('artifacts/pbs_sog_learning_lab_20261121/last_claim')


def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());OUT.mkdir(exist_ok=True)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


class Learner:
    def __init__(self,game,method,rate):
        self.game,self.method,self.rate=game,method,rate
        self.uniform=game.uniform();self.p=self.uniform.clone();self.state=torch.zeros_like(self.p)
        self.sums=torch.zeros_like(self.p);self.total=torch.zeros_like(self.p[...,:1]);self.count=game.d.new_zeros(())
        self.graph=None

    def probs(self,z):
        mask=self.game.legal[None,:,None]
        if self.method=='rm':
            z=z.clamp_min(0)*mask;mass=z.sum(-1,keepdim=True)
            return torch.where(mass>0,z/mass.clamp_min(1e-30),self.uniform)
        return torch.softmax(z.masked_fill(~mask,-torch.inf),-1)

    def q(self,p):
        grad,mass,_=self.game.derivatives(p)
        return grad/mass[...,None].clamp_min(1e-30),mass

    def step(self):
        q,mass=self.q(self.p);adv=q-(q*self.p).sum(-1,keepdim=True)
        # This occupancy-weighted average is a legal Markov policy. It is NOT
        # the reach-aware average of the complete perfect-recall strategies.
        self.sums.add_((self.count+1)*mass[...,None]*self.p)
        self.total.add_((self.count+1)*mass[...,None])
        if self.method=='rm':self.state.add_(adv).clamp_min_(0)
        else:
            look=self.probs(self.state+self.rate*adv)
            q2,_=self.q(look);adv2=q2-(q2*look).sum(-1,keepdim=True)
            self.state.add_(self.rate*adv2)
            self.state.sub_(self.state.amax(-1,keepdim=True)).clamp_min_(-40)
        self.p.copy_(self.probs(self.state));self.count.add_(1)

    def average(self):
        # Normalize the accumulated action masses themselves. Dividing by a
        # separately accumulated occupancy both drifts and loses normalization
        # when a positive occupancy is smaller than an arbitrary clamp floor.
        scale=self.sums.amax(-1,keepdim=True)
        scaled=self.sums/torch.where(scale>0,scale,1.)
        mass=scaled.sum(-1,keepdim=True)
        return torch.where(mass>0,scaled/torch.where(mass>0,mass,1.),self.uniform)

    def reset(self):
        self.p.copy_(self.uniform);self.state.zero_();self.sums.zero_();self.total.zero_();self.count.zero_()

    def compile(self):
        self.reset();self.step();self.step();torch.cuda.synchronize();self.reset()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):self.step()
        self.graph=graph;self.reset()


@torch.no_grad()
def evaluate(game,policy,tag,updates,games):
    api=LastClaimPolicy(policy,game) if torch.is_tensor(policy) else policy
    scores={};start=time.perf_counter()
    for seat in (0,1):
        target=SimpleNamespace(seat=seat,search=SimpleNamespace(d=game.d,t=game.t),tensor_probabilities=api.tensor_probabilities)
        attacker=ActualD1(target);players=[attacker,attacker];players[seat]=target
        values=[]
        for i in range(games):
            # Common independent public-trajectory seeds across all checkpoints.
            r=play(game.d,game.t,players,np.random.default_rng(511219+seat*100000+i),tracked=seat)
            values.append(r['score'])
        scores[f'P{seat+1}']=stats(values)
    log(stage='d1',tag=tag,updates=updates,scores=scores,gap_pp=100-sum(v['win_percent'] for v in scores.values()),seconds=time.perf_counter()-start,games=games,
        estimator='Exact compatible-hand integration; public trajectories sampled; no rollout control',
        d1_numerics='normalized_earliest_tie_1e-12')
    return scores


@torch.no_grad()
def main(a):
    global OUT
    if a.tag:OUT=OUT.with_name(a.tag)
    elif a.memory!=1:OUT=OUT.with_name(f'last_{a.memory}_claims')
    if a.mixture_members is None:a.mixture_members=32 if a.memory==1 else 0
    if a.launch:
        import subprocess
        OUT.mkdir(exist_ok=True)
        with (OUT/'worker.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    d,t,c=setup();game=(LastClaimGame if a.memory==1 else TwoClaimGame)(d,t)
    configs=[('rm',1.),('extragrad',.25),('extragrad',1.)]
    if a.methods:configs=[z for z in configs if z[0] in a.methods.split(',')]
    for method,rate in configs:
        tag=f'{method}_{rate:g}';learner=Learner(game,method,rate);start=time.perf_counter()
        log(stage='compile',tag=tag);learner.compile();torch.cuda.synchronize()
        began=time.perf_counter()
        for _ in range(32):learner.graph.replay()
        torch.cuda.synchronize();seconds=(time.perf_counter()-began)/32
        log(stage='timing',tag=tag,seconds_per_update=seconds,estimated_2048_seconds=2048*seconds,compile_seconds=began-start,
            allocated_gib=torch.cuda.memory_allocated()/2**30)
        if seconds>a.max_seconds_per_update:raise RuntimeError('Timing gate exceeded; tune before full screen')
        checkpoints=[v for v in (128,512,2048,8192) if v<=a.steps]
        if a.steps not in checkpoints:checkpoints.append(a.steps)
        population=[];weights=[];stride=max(1,a.steps//a.mixture_members) if a.mixture_members else a.steps+1
        for updates in checkpoints:
            before=time.perf_counter()
            for it in range(int(learner.count)+1,updates+1):
                learner.graph.replay()
                if a.mixture_members and it%stride==0:
                    population.append(learner.p.clone());weights.append(it)
            torch.cuda.synchronize();p=learner.average();v=game.evaluate(p)
            error=float((p.sum(-1)-1).abs().max())
            assert torch.isfinite(p).all() and error<1e-5,dict(finite=bool(torch.isfinite(p).all()),normalization_error=error)
            legacy=torch.where(learner.total>0,learner.sums/learner.total.clamp_min(1e-30),learner.uniform)
            log(stage='trained',tag=tag,updates=updates,seconds=time.perf_counter()-before,value=float((v[0,0]*d).sum()),
                root_call=float(p[0,0,:,0].sum()),root_entropy=float(-(p[0,0]*p[0,0].clamp_min(1e-30).log()).sum(-1).mean()),
                normalization_error=error,legacy_normalization_error=float((legacy.sum(-1)-1).abs().max()),
                positive_occupancies_below_floor=int(((learner.total>0)&(learner.total<1e-30)).sum()))
            del legacy
            evaluate(game,p,tag,updates,a.games)
        # Save only the final playable policies, not every diagnostic checkpoint.
        torch.save(dict(policy=p.cpu(),current=learner.p.cpu(),method=method,rate=rate,updates=a.steps),OUT/f'{tag}.pt')
        if a.score_current:evaluate(game,learner.p,tag+'_current',a.steps,a.games)
        if population:
            policies=torch.stack(population);w=d.new_tensor(weights)
            mixture=CompactPolicyMixture(policies,w,game)
            evaluate(game,mixture,tag+'_private_mixture',a.steps,a.games)
            torch.save(dict(policies=policies.cpu(),weights=w.cpu(),memory=a.memory),OUT/f'{tag}_mixture.pt')
            del mixture,policies,w,population
        learner.graph.reset();del learner,p,v;gc.collect();torch.cuda.empty_cache()
    log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2048);p.add_argument('--games',type=int,default=128)
    p.add_argument('--max-seconds-per-update',type=float,default=.5);p.add_argument('--launch',action='store_true')
    p.add_argument('--memory',type=int,choices=[1,2],default=1);p.add_argument('--methods',default='')
    p.add_argument('--score-current',action='store_true')
    p.add_argument('--mixture-members',type=int,default=None)
    p.add_argument('--tag',default='')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
