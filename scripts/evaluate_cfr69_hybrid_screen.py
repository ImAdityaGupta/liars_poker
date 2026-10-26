"""Matched endpoint comparisons and frozen-opponent replay for the hybrid screen."""
import argparse,json,sys,gc
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from liars_poker.training.average_policy_refit import atomic_json,utc
from scripts.screen_cfr69_hybrid_average import load_state,frozen_opponents,score_policy,summary,M
from scripts.cfr69_neural_suffix_policy import SuffixPolicy


def main(a):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    root=a.root;results={};control=root/'arms/control'
    controls={p.name:p for p in (control/'evaluations').iterdir() if p.name!='baseline' and (p/'metrics.json').exists()}
    for arm in sorted((root/'arms').iterdir()):
        for label,ref in controls.items():
            ev=arm/'evaluations'/label
            if not (ev/'metrics.json').exists():continue
            assert json.loads((ev/'sampling.json').read_text())==json.loads((ref/'sampling.json').read_text())
            scores=json.loads((ev/'metrics.json').read_text())
            for key,value in scores.items():
                delta=np.load(ev/f'{key}_samples.npy').astype(np.float64)-np.load(ref/f'{key}_samples.npy')
                value['paired_vs_control']=summary(delta)
            results[f'{arm.name}/{label}']=scores
    atomic_json(root/'paired_results.json',results)
    if a.pairs_only:return
    state=load_state(root/'source_checkpoint.pt.zst');out=root/'frozen_eval';out.mkdir(exist_ok=True)
    avg,current=frozen_opponents(state,out);del state;gc.collect()
    opponents=[('frozen_online_P2',avg),('frozen_current_P2',current)]
    for name in ['control']+[p.name for p in sorted((root/'arms').iterdir()) if p.name!='control']:
        arm=root/'arms'/name;snap=sorted((arm/'snapshots').glob('*i'))[-1]
        policy=SuffixPolicy(snap/'average_policy',M,prefix_mode='p1')
        score_policy(policy,out/name,opponents,games=65536,reference=None if name=='control' else out/'control')
        del policy;gc.collect();torch.cuda.empty_cache()
    atomic_json(out/'complete.json',dict(status='complete',utc=utc()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--pairs-only',action='store_true');main(p.parse_args())
