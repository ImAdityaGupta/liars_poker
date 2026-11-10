"""Same32 opening seeds: repeated neural blocks versus accurate terminal tails."""
import os,sys,json,time,subprocess
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.pbs18_core import Tree,game18
from scripts.pbs18_value_v2 import load_value_model
from scripts.pbs18_matched_oracle import MatchedOracle
from scripts.pbs18_hidden import realization_contribution


@torch.no_grad()
def main():
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    out=Path('artifacts/pbs18_20261104/paired32_terminal_tail');out.mkdir(exist_ok=True)
    start=time.perf_counter()
    def log(**z):
        z={'seconds':time.perf_counter()-start,**z};print(json.dumps(z),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(z)+'\n')
    d,t,c=game18('cuda');full=Tree(d,t,-1,0);trunk=Tree(d,t,-1,0,depth=2)
    net=load_value_model('artifacts/pbs18_20261104/block_learning/round16/model.pt',d,t,c)
    baseline=torch.load('artifacts/pbs18_20261104/block_learning/final_round16/policy.pt',map_location='cuda',weights_only=True)
    oracle=MatchedOracle(full,trunk,log=lambda **z:None)
    total=torch.zeros_like(full.uniform);prefix_total=torch.zeros_like(trunk.uniform);draws_all=[];scores=[]
    root=d.new_full((1,10),.1)
    for begin in range(0,32,8):
        rng=np.random.default_rng(9731+1009*begin)
        draws=rng.choice(np.arange(1,257),size=8,p=np.arange(1,257)/(256*257/2));draws_all.extend(draws.tolist())
        x=root.expand(8,-1)
        # Match the original evaluator's batched initial solve, RNG and update convention.
        solved=trunk.solve(x,x,updates=256,model=net,sample_iterations=draws,
                           compute_values=False,evaluate_result=False,graph=True)
        opening=solved['sampled_policy']
        for j in range(8):
            prefix_total.add_(realization_contribution(trunk,opening[j:j+1]))
            complete,_=oracle.extend(opening[j:j+1],root,root)
            total.add_(realization_contribution(full,complete))
            log(kind='seed_complete',seeds=begin+j+1,total=32,opening_iteration=int(draws[j]),oracle_seconds=oracle.seconds)
        mixed=full.normalize_strategy(total);ev=full.evaluate(mixed,root,root)
        score=dict(seeds=begin+8,**{k:float(ev[k][0]) for k in ('gap_percent','p1_win','p2_win')})
        scores.append(score);log(kind='evaluation',**score)
        (out/'scores.json').write_text(json.dumps(scores,indent=2))
    prefix=trunk.normalize_strategy(prefix_total)
    old_prefix=baseline['policy'][:,oracle.trunk_edges]
    # Compare all opening hand/action probabilities, not just the initial action.
    mismatch=float((prefix-old_prefix).abs().max())
    assert mismatch<1e-5,dict(prefix_mismatch=mismatch)
    actual=full.evaluate(baseline['policy'],root,root)
    summary=dict(actual={k:float(actual[k][0]) for k in ('gap_percent','p1_win','p2_win')},
                 terminal_tail=scores[-1],opening_probability_max_difference=mismatch,
                 seeds=32,draws=draws_all,seconds=time.perf_counter()-start,
                 accepted_oracle_gap_max=oracle.max_gap)
    torch.save(dict(policy=mixed.cpu(),result=scores[-1]),out/'policy.pt')
    (out/'summary.json').write_text(json.dumps(summary,indent=2));log(kind='paired_result',**summary)
    subprocess.run([sys.executable,'scripts/verify_pbs18_policy_numpy.py','--policy',str(out/'policy.pt'),
                    '--out',str(out/'independent.json')],check=True)
    log(kind='complete')


if __name__=='__main__':main()
