"""Frozen P1 averaging screen, with paired GPU whole-game evaluations."""
import argparse, copy, gc, json, math, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.policies.neural import NeuralMLP
from liars_poker.serialization import save_policy, load_policy
from liars_poker.training.average_policy_refit import atomic_json, utc
from liars_poker.training.hybrid_p2 import HybridP2
from scripts.cfr69_neural_suffix_policy import SuffixPolicy, responder
from scripts.evaluate_cfr69_neural_suffix import play
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution

B=Path('artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
J=Path('artifacts/cfr69_opening_rollout_bench_20261020/j_policy')
M=Path('artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000')
R=Path('artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000')


def summary(x):
    x=np.asarray(x,dtype=np.float64);half=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(win=float(x.mean()),ci95=[float(x.mean()-half),float(x.mean()+half)])


def load_state(path):
    scratch=Path('/dev/shm')/f'cfr69_screen_{__import__("os").getpid()}.pt'
    try:
        subprocess.run(['zstd','-dq','-f',str(path),'-o',str(scratch)],check=True)
        return torch.load(scratch,map_location='cpu',weights_only=False)
    finally:
        scratch.unlink(missing_ok=True)


class RegretLogits(torch.nn.Module):
    """Expose regret matching through the evaluator's batched softmax interface."""
    def __init__(self,net):
        super().__init__();self.net=net

    def forward(self,x):
        v=self.net(x).relu();h=x[:,6:75]
        last=torch.where(h>0,torch.arange(69,device=x.device),-1).amax(1)
        legal=torch.cat(((last>=0)[:,None],torch.arange(69,device=x.device)[None]>last[:,None]),1)
        v=v*legal
        return torch.where(v.sum(1,keepdim=True)>0,v.log(),torch.zeros_like(v))


def frozen_opponents(state,out):
    online,spec=load_policy(str(B));online.model_p1.load_state_dict(state['strategy_nets'][0])
    online.model_p2.load_state_dict(state['strategy_nets'][1])
    save_policy(online,str(out/'online_policy'))
    engine=BatchedOpeningRollout(str(B),'cuda')
    pairs,w=deal_distribution(spec,engine.hands)
    hybrid=HybridP2(M,R,engine.hand_features,pairs,w);hybrid.load_state_dict(state['hybrid_p2'])
    hybrid.export(out)
    average=SuffixPolicy(out/'online_policy',M,out)
    current=SuffixPolicy(out/'online_policy',M,out)
    current.engine.model=list(current.engine.model)
    for pid in (0,1):
        net=NeuralMLP(75,70,hidden_sizes=state['config']['regret_hidden_sizes']).cuda().eval()
        net.load_state_dict(state['regret_nets'][pid]);current.engine.model[pid]=RegretLogits(net).eval()
    first=hybrid.regrets[0];legal=torch.arange(70,device='cuda')[None,None]>torch.arange(69,device='cuda')[:,None,None]+1
    legal=legal.expand_as(first).clone();legal[:,:,0]=True
    den=first.sum(2,keepdim=True)
    current.prefix.tables[2]=torch.where(den>0,first/den.clamp_min(1e-30),legal/legal.sum(2,keepdim=True))
    v=hybrid.regrets[1];widths=hybrid.row_width
    den=torch.repeat_interleave(torch.segment_reduce(v,'sum',lengths=widths),widths)
    current.prefix.tables[3]=torch.where(den>0,v/den.clamp_min(1e-30),torch.repeat_interleave(widths.reciprocal(),widths))
    # Check the softmax-compatible current policy against direct regret matching.
    x=torch.cat((engine.hand_features.repeat(2,1),torch.zeros((252,69),device='cuda')),1)
    x[:,6+10]=1;x[:,6+20]=1;x[:,6+30]=1;x[:,6+40]=1
    for model in current.engine.model:
        raw=model.net(x).relu();legal=torch.cat((torch.ones((252,1),device='cuda',dtype=torch.bool),torch.arange(69,device='cuda')[None].expand(252,-1)>40),1)
        raw*=legal;total=raw.sum(1,keepdim=True)
        expected=torch.where(total>0,raw/total.clamp_min(1e-30),legal/legal.sum(1,keepdim=True))
        actual=model(x).masked_fill(~legal,-torch.inf).softmax(1)
        torch.testing.assert_close(actual,expected,atol=2e-7,rtol=2e-6)
    del hybrid,engine;gc.collect();torch.cuda.empty_cache()
    return average,current


def score_policy(policy,out,opponents,games=65536,batch=4096,seed=2026102608,reference=None):
    out.mkdir(parents=True,exist_ok=True);pairs,w=deal_distribution(policy.spec,policy.engine.hands)
    results={}
    for name,other in opponents:
        br=responder(policy) if other is None else None
        rng=np.random.default_rng(seed);values=[];start=time.time()
        for at in range(0,games,batch):
            n=min(batch,games-at);deals=pairs[rng.choice(len(pairs),n,p=w)]
            values.append(play(policy,0,deals,rng.random((n,70),dtype=np.float32),other,br))
            atomic_json(out/'progress.json',dict(status='evaluating',opponent=name,games=at+n,total=games,utc=utc()))
        x=np.concatenate(values).astype(np.float64);results[name]=dict(**summary(x),games=len(x),seconds=time.time()-start)
        if reference and (reference/f'{name}.npy').exists():
            meta=json.loads((reference/'sampling.json').read_text())
            assert meta==dict(seed=seed,games=games,batch=batch)
            results[name]['paired_change']=summary(x-np.load(reference/f'{name}.npy'))
        np.save(out/f'{name}.npy',x.astype(np.float32))
        if br:
            br._probs.rows.clear();br._reach.cache_clear();policy.engine.later_choices.clear();policy.engine.responder=None
        atomic_json(out/'metrics.json',results)
    atomic_json(out/'sampling.json',dict(seed=seed,games=games,batch=batch))
    atomic_json(out/'progress.json',dict(status='complete',utc=utc()))
    return results


def main(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high');a.out.mkdir(parents=True,exist_ok=True)
    state=load_state(a.checkpoint);atomic_json(a.out/'status.json',dict(status='loading',iteration=state['iteration'],utc=utc()))
    frozen=a.out/'frozen';frozen.mkdir(exist_ok=True)
    avg,current=frozen_opponents(state,frozen)
    opponents=[('fresh_D1',None),('frozen_online_P2',avg),('frozen_current_P2',current),
               ('B',BatchedOpeningRollout(str(B),'cuda')),('J',BatchedOpeningRollout(str(J),'cuda')),
               ('R06_B',SuffixPolicy(B,M,R))]
    base=SuffixPolicy(B,M,prefix_mode='p1')
    score_policy(base,a.out/'baseline',opponents,games=a.games)
    s=state['strategy_buffers'][0];n=s['size']
    rows=tuple(s[k][:n].cuda() for k in ('features','targets','legal_masks','weights'))
    rng=np.random.default_rng(2026102610);held=torch.as_tensor(rng.choice(n,min(8192,n//10),replace=False),device='cuda')
    eligible=torch.ones(n,dtype=torch.bool,device='cuda');eligible[held]=False;train_ids=eligible.nonzero(as_tuple=True)[0]
    # Proportional sampling: precompute a CDF, not an O(N) multinomial per batch.
    tw=rows[3][train_ids].double();cdf=tw.cumsum(0);cdf/=cdf[-1].clone()
    assert torch.isfinite(cdf).all() and cdf[-1]==1 and torch.all(tw>=0)
    # Exact tiny categorical/weighted-loss equivalence check.
    toy_w=torch.tensor([1.,2.,7.],device='cuda');toy_l=torch.tensor([.2,1.,3.],device='cuda')
    torch.testing.assert_close((toy_l*toy_w).sum()/toy_w.sum(),(toy_l*(toy_w/toy_w.sum())).sum())
    results={};arms=[('A0_control',5000,1e-3,False),('A1_short',1000,1e-3,False),
                      ('A2_long',15000,1e-3,False),('A3_proportional',5000,1e-3,True),('A4_lower_lr',5000,3e-4,False)]
    if a.smoke:arms=[('smoke_uniform',2,1e-3,False),('smoke_proportional',2,1e-3,True)]
    for name,steps,peak,proportional in arms:
        directory=a.out/name;directory.mkdir(exist_ok=True)
        policy,_=load_policy(str(frozen/'online_policy'));model=policy.model_p1.cuda().train()
        opt=torch.optim.Adam(model.parameters(),lr=peak);opt.load_state_dict(copy.deepcopy(state['strategy_optimizers'][0]))
        torch.manual_seed(17031+state['iteration']);start=time.perf_counter()
        for step in range(steps):
            for group in opt.param_groups:group['lr']=1e-5+.5*(peak-1e-5)*(1+math.cos(math.pi*step/max(1,steps-1)))
            if proportional:
                ids=train_ids[torch.searchsorted(cdf,torch.rand(16384,device='cuda',dtype=torch.float64)).clamp_max(len(train_ids)-1)]
            else:ids=train_ids[torch.randint(len(train_ids),(16384,),device='cpu').cuda()]
            x,y,mask,w=(v[ids] for v in rows)
            loss=-(y*torch.log_softmax(model(x).masked_fill(~mask,-1e9),1)).sum(1)
            if not proportional:loss=loss*w/w.mean().clamp_min(1e-8)
            loss=loss.mean();opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(norm):raise FloatingPointError('Invalid average fit')
            opt.step()
            if (step+1)%250==0:atomic_json(a.out/'status.json',dict(status='fitting',arm=name,step=step+1,total=steps,utc=utc()))
        torch.cuda.synchronize();elapsed=time.perf_counter()-start
        with torch.inference_mode():
            x,y,mask,w=(v[held] for v in rows);pred=model(x).masked_fill(~mask,-1e9).softmax(1)
            ce=(-(y*pred.clamp_min(1e-30).log()).sum(1)*w).sum()/w.sum()
            tv=((pred-y).abs().sum(1)*.5*w).sum()/w.sum()
        save_policy(policy.eval(),str(directory/'average_policy'))
        candidate=SuffixPolicy(directory/'average_policy',M,prefix_mode='p1')
        metrics=score_policy(candidate,directory/'evaluation',opponents,games=a.games,reference=a.out/'baseline')
        if (a.out/'A0_control/evaluation/sampling.json').exists():
            for key in metrics:
                delta=np.load(directory/'evaluation'/f'{key}.npy').astype(np.float64)-np.load(a.out/'A0_control/evaluation'/f'{key}.npy')
                metrics[key]['paired_vs_control']=summary(delta)
        results[name]=dict(fit_seconds=elapsed,steps=steps,peak_lr=peak,proportional=proportional,
                           heldout_ce=float(ce),heldout_tv=float(tv),metrics=metrics)
        atomic_json(a.out/'results.json',results);print(json.dumps({name:results[name]}),flush=True)
        del candidate,policy,model,opt;gc.collect();torch.cuda.empty_cache()
    # Same-checkpoint online/current controls, including the correct batched D1 interface.
    online=SuffixPolicy(frozen/'online_policy',M,prefix_mode='p1')
    cp=SuffixPolicy(frozen/'online_policy',M,prefix_mode='p1');cp.engine.model=current.engine.model
    for name,policy in [('online',online),('current',cp)]:
        results[name]=dict(metrics=score_policy(policy,a.out/name/'evaluation',opponents,games=a.games,reference=a.out/'baseline'))
    atomic_json(a.out/'results.json',results)
    atomic_json(a.out/'status.json',dict(status='complete',iteration=state['iteration'],heldout_rows=len(held),utc=utc()))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--games',type=int,default=65536);ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    try:main(args)
    except BaseException as exc:
        atomic_json(args.out/'status.json',dict(status='failed',error=repr(exc),utc=utc()));raise
