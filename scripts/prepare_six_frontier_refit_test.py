"""Locked prediction test on the new policy's actual frontier distribution."""
import json,shutil
from collections import Counter
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,atomic,save
from scripts.prepare_six_frontier_holdout import key

def main(n=512):
    dest=OUT/'refit_test'
    if (dest/'selection.json').exists():return
    raw=torch.load(OUT/'refit_collection/frontiers.pt',map_location='cpu',weights_only=False)
    available=[];excluded=Counter()
    for source in raw:
        if not (OUT/f'teachers/e65536/tree_{source["last"]:02d}.json').exists():
            excluded[source['last']]+=1;continue
        r=dict(source)
        if r['actor']:r['x'],r['y']=r['y'],r['x']
        r.update(actor=0,family='test',kind='refit_distribution_original',source_history=r['history'],donor_history=r['history'])
        r['key']=key(r);available.append(r)
    rng=np.random.default_rng(202612011206)
    sample=[available[int(i)] for i in rng.integers(len(available),size=n)]
    unique={r['key']:r for r in sample};save(dest/'inputs.pt',list(unique.values()))
    secondary=OUT/'holdout/secondary_comparison.json'
    if secondary.exists():shutil.copyfile(secondary,dest/'secondary_comparison.json')
    result=dict(draws=n,unique=len(unique),available_visits=len(available),all_visits=len(raw),
        excluded_claim_visits=dict(excluded),keys=[r['key'] for r in sample],
        claims=dict(Counter(r['last'] for r in sample)),
        selected_model_sha256=json.loads((OUT/'matrix_selection.json').read_text())['selected']['sha256'],
        method='IID draws from the independently collected refit2780 actual frontier visits; no augmentation or test-based selection.',
        caveat='Conditional on this empirical frontier collection and existing frozen teacher trees. Bootstrap covers test-position sampling, not collection or teacher bias. Histories need not be new, but actual refit ranges are used. No fitting uses these labels.')
    atomic(dest/'selection.json',result);print(json.dumps({k:v for k,v in result.items() if k!='keys'},indent=2))

if __name__=='__main__':main()
