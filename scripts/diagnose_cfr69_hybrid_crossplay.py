"""Frozen paired cross-play and replay-weight audit; never updates the trainer."""
import argparse,gc,json,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.policies.neural import NeuralMLP
from liars_poker.training.average_policy_refit import atomic_json
from scripts.cfr69_neural_suffix_policy import SuffixPolicy
from scripts.evaluate_cfr69_neural_suffix import play
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution

B=Path('artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
M=Path('artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000')


def summary(x):
    x=np.asarray(x,dtype=np.float64);half=1.96*x.std(ddof=1)/np.sqrt(len(x))
    return dict(mean=float(x.mean()),ci95=[float(x.mean()-half),float(x.mean()+half)])


class CurrentPolicy(SuffixPolicy):
    @torch.inference_mode()
    def probs(self,history,last,hand,depth):
        if self.prefix.is_fixed(depth):return self.prefix.probs_ids(history,hand,depth)
        values=self.engine.model[depth%2](torch.cat((self.engine.hand_features[hand],history),1)).relu()
        mask=torch.cat((torch.ones((len(hand),1),device='cuda',dtype=torch.bool),
            self.engine.claim_indices[None]>last[:,None]),1)
        if depth==0:mask[:,0]=False
        values*=mask;total=values.sum(1,keepdim=True)
        return torch.where(total>0,values/total.clamp_min(1e-8),mask/mask.sum(1,keepdim=True))


def models(states,hidden):
    result=[]
    for state in states:
        model=NeuralMLP(75,70,hidden_sizes=hidden).cuda().eval();model.load_state_dict(state)
        for p in model.parameters():p.requires_grad_(False)
        result.append(model)
    return result


def main(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    a.out.mkdir(parents=True,exist_ok=True)
    scratch=Path('/dev/shm/cfr69_hybrid_crossplay_checkpoint.pt')
    try:
        subprocess.run(['zstd','-dq','-f',str(a.run/'latest_checkpoint.pt.zst'),'-o',str(scratch)],check=True)
        state=torch.load(scratch,map_location='cpu',weights_only=False)
    finally:scratch.unlink(missing_ok=True)
    snapshot=a.run/'snapshots'/f'{state["experiment_progress"]["last_snapshot"]:08d}i'
    assert (snapshot/'READY.json').exists()
    audit=dict(checkpoint_iteration=state['iteration'],snapshot=str(snapshot),games=a.games,
               seed=2026102603,batch=a.batch,config=state['config'],weights=[])
    for pid,buf in enumerate(state['strategy_buffers']):
        w=buf['weights'].numpy().astype(np.float64);sorted_w=np.sort(w);total=w.sum()
        sample_rng=np.random.default_rng(719+pid)
        minibatch=w[sample_rng.integers(len(w),size=(100,16384))]
        rows=dict(player=pid+1,size=buf['size'],seen=buf['seen'],
            ess=float(total**2/np.square(w).sum()),ess_fraction=float(total**2/np.square(w).sum()/len(w)),
            quantiles=np.quantile(w,[0,.5,.9,.99,.999,1]).tolist(),
            top_one_percent_mass=float(sorted_w[-max(1,len(w)//100):].sum()/total),
            batch_ess_median=float(np.median(minibatch.sum(1)**2/np.square(minibatch).sum(1))),depths=[])
        depths=buf['features'][:,6:75].sum(1).numpy().astype(np.int32)
        for depth in np.unique(depths):
            at=depths==depth
            rows['depths'].append(dict(depth=int(depth),records=int(at.sum()),weight_mass=float(w[at].sum()/total)))
        audit['weights'].append(rows)
    atomic_json(a.out/'audit.json',audit)
    regret_models=models(state['regret_nets'],state['config']['regret_hidden_sizes'])
    online_models=models(state['strategy_nets'],state['config']['strategy_hidden_sizes'])
    baseline=SuffixPolicy(B,M,prefix_mode='p1')
    average=SuffixPolicy(snapshot/'average_policy',M,prefix_mode='p1')
    online=SuffixPolicy(B,M,prefix_mode='p1');online.engine.model=online_models
    current=CurrentPolicy(B,M,prefix_mode='p1');current.engine.model=regret_models
    opponent_average=SuffixPolicy(snapshot/'average_policy',M,snapshot)
    opponent_current=CurrentPolicy(B,M,snapshot);opponent_current.engine.model=regret_models
    first=state['hybrid_p2']['regrets'][0].cuda()
    legal=opponent_current.prefix.cols[None,None,:]>torch.arange(69,device='cuda')[:,None,None]+1
    legal=legal.expand(69,126,70).clone();legal[:,:,0]=True
    total=first.sum(2,keepdim=True)
    opponent_current.prefix.tables[2]=torch.where(total>0,first/total.clamp_min(1e-30),legal/legal.sum(2,keepdim=True))
    second=state['hybrid_p2']['regrets'][1].cuda()
    widths=opponent_current.prefix.widths.repeat_interleave(126)
    sums=torch.repeat_interleave(torch.segment_reduce(second,'sum',lengths=widths),widths)
    fallback=torch.repeat_interleave(widths.reciprocal(),widths)
    opponent_current.prefix.tables[3]=torch.where(sums>0,second/sums.clamp_min(1e-30),fallback)
    del state,first,second,sums,widths,fallback;gc.collect();torch.cuda.empty_cache()
    pairs,weights=deal_distribution(baseline.spec,baseline.engine.hands)
    results={}
    for opponent_name,opp in [('average_P2',opponent_average),('current_P2',opponent_current)]:
        arrays={};audits={};start=time.perf_counter()
        for name,p1 in [('B_suffix',baseline),('O4_suffix',average),('online_suffix',online),('current_suffix',current)]:
            rng=np.random.default_rng(audit['seed']);scores=[];early=[];reach=[]
            for at in range(0,a.games,a.batch):
                n=min(a.batch,a.games-at);deals=pairs[rng.choice(len(pairs),n,p=weights)]
                draws=rng.random((n,70),dtype=np.float32);info={}
                scores.append(play(p1,0,deals,draws,other=opp,audit=info))
                early.append(info['early']);reach.append(info['reach'])
            x=np.concatenate(scores).astype(np.float64);e=np.concatenate(early);r=np.concatenate(reach)
            arrays[name]=x;audits[name]=(e,r)
            result=dict(win=summary(x),reach_third=float(r.mean()),early_win=float(e.mean()))
            if name!='B_suffix':
                np.testing.assert_array_equal(e,audits['B_suffix'][0]);np.testing.assert_array_equal(r,audits['B_suffix'][1])
                delta=x-arrays['B_suffix'];result['paired_change']=summary(delta)
                ratio=delta.mean()/r.mean();influence=(delta-ratio*r)/r.mean()
                half=1.96*influence.std(ddof=1)/np.sqrt(len(r))
                result['conditional_change']=dict(mean=float(ratio),ci95=[float(ratio-half),float(ratio+half)])
            results[f'{opponent_name}/{name}']=result
            np.save(a.out/f'{opponent_name}_{name}_scores.npy',x.astype(np.float32))
            atomic_json(a.out/'results.json',results)
            print(json.dumps({f'{opponent_name}/{name}':result}),flush=True)
        print(json.dumps(dict(opponent=opponent_name,seconds=time.perf_counter()-start)),flush=True)
    atomic_json(a.out/'complete.json',dict(status='complete',**{k:audit[k] for k in ('checkpoint_iteration','snapshot','games','seed','batch')}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--games',type=int,default=524288);p.add_argument('--batch',type=int,default=8192)
    main(p.parse_args())
