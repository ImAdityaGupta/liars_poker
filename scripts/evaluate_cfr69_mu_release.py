"""Matched fresh replay of M10+B and mu11+S, without rebuilding attackers."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.evaluate_cfr69_mu import evaluate
from scripts.run_cfr69_nested_table_first import write_json

ROOT=Path('artifacts/cfr69_mu_meta_20261026')
OUT=ROOT/'release_comparison'
BASE='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
M10='artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000'

def estimate(x):
    x=np.asarray(x,np.float64);m=float(x.mean());h=float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(mean=m,ci95=[m-h,m+h])

def main():
    torch.set_num_threads(1);OUT.mkdir(parents=True,exist_ok=True)
    cfg=OUT/'m10_config';cfg.mkdir(exist_ok=True)
    write_json(cfg/'frozen_s.json',dict(suffix=BASE))
    with np.load(OUT/'m10_attacker.npz') as data:early=data['first_one']
    assert early.shape==(69,126)
    assert np.all((early==-1)|(early>np.arange(69)[:,None])) and early.max()<69
    np.save(OUT/'m10_first.npy',early)
    mu_early=ROOT/'evaluation_mu11/optimized_early_d1/p2_first_optimized.npy'
    choices=np.load(mu_early)
    assert choices.shape==(69,126)
    assert np.all((choices==-1)|(choices>np.arange(69)[:,None])) and choices.max()<69
    write_json(OUT/'sampling.json',dict(games=524288,batch=4096,seed=202610271,
        method='Exact CALL integration; matched chance deals and raise RNG. Saved optimized first decisions, own full receding D1 thereafter.',
        caveat='Replay CIs exclude attacker construction noise; saved M10 and mu attackers had different construction budgets.'))
    for name,root,snap,first in [('M10',cfg,M10,OUT/'m10_first.npy'),
                              ('mu11',ROOT,ROOT/'solve_mu11/snapshot_04000',mu_early)]:
        evaluate(root,snap,OUT/name,games=524288,batch=4096,only='D1,B,J',seed=202610271)
        evaluate(root,snap,OUT/name/'optimized',games=524288,batch=4096,early=first,seed=202610271)
    results={}
    for name in ('M10','mu11'):
        metrics=json.loads((OUT/name/'metrics.json').read_text())
        metrics.update(json.loads((OUT/name/'optimized/metrics.json').read_text()))
        results[name]=metrics
    differences={}
    for mode in ('D1','B','J','optimized_early_D1'):
        sub=Path('optimized') if mode=='optimized_early_D1' else Path('.')
        x=np.load(OUT/'mu11'/sub/(mode+'_samples.npy')).astype(np.float64)
        y=np.load(OUT/'M10'/sub/(mode+'_samples.npy')).astype(np.float64)
        differences[mode]=estimate(x-y)
    write_json(OUT/'summary.json',dict(scores=results,mu11_minus_M10=differences,completed=time.time()))
    print(json.dumps(dict(scores=results,mu11_minus_M10=differences)),flush=True)

if __name__=='__main__':main()
