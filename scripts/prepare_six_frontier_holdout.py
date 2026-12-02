"""Select a locked, independent prediction test; no GPU or label generation."""
from collections import Counter
import hashlib,json
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,atomic,save

def key(r):
    return hashlib.sha256(str(r['last']).encode()+r['x'].numpy().tobytes()+r['y'].numpy().tobytes()).hexdigest()

def main(n=256):
    dest=OUT/'holdout'
    if (dest/'selection.json').exists():raise RuntimeError('Independent test already selected; do not resample after seeing results')
    training=torch.load(OUT/'inputs_expanded.pt',weights_only=False)
    used={r[k] for r in training for k in ('source_history','donor_history')}
    oldkeys={key(r) for r in training}
    raw=torch.load(OUT/'expanded/frontiers.pt',weights_only=False)
    available=[]
    for source in raw:
        if source['history'] in used:continue
        r=dict(source)
        if r['actor']:r['x'],r['y']=r['y'],r['x']
        r.update(actor=0,family='test',kind='independent_original',source_history=r['history'],donor_history=r['history'])
        r['key']=key(r)
        if r['key'] not in oldkeys:available.append(r)
    assert len(available)>=n
    rng=np.random.default_rng(202612010840)
    sample=[available[int(i)] for i in rng.integers(len(available),size=n)]
    unique={r['key']:r for r in sample};save(dest/'inputs.pt',list(unique.values()))
    result=dict(draws=n,unique=len(unique),available_visits=len(available),all_visits=len(raw),
        excluded_histories=len(used),keys=[r['key'] for r in sample],
        claims=dict(Counter(r['last'] for r in sample)),
        selected_model_sha256=json.loads((OUT/'matrix_selection.json').read_text())['selected']['sha256'],
        method='IID draws from existing frontier visits after excluding every training/validation source and donor history and every previously labeled PBS.',
        caveat='Tests new histories conditional on exclusion, not the complete original frontier distribution. No fitting or model selection uses this test.')
    atomic(dest/'selection.json',result);print(json.dumps({k:v for k,v in result.items() if k!='keys'},indent=2))

if __name__=='__main__':main()
