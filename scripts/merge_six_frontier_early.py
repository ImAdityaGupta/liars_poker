"""Add diverse real early frontiers; retain the original dataset and labels."""
import hashlib,json
from collections import Counter
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,save,atomic
from scripts.label_six_frontier import inputs

def family(history):return 'valid' if int(hashlib.sha256(str(history).encode()).hexdigest()[:8],16)%5==0 else 'train'

def main():
    collection=json.loads((OUT/'expanded/collection.json').read_text())
    assert collection['games']==collection['requested']==262144,'Expanded collection is not complete'
    rows=torch.load(OUT/'inputs.pt',weights_only=False);all_records=torch.load(OUT/'expanded/frontiers.pt',weights_only=False)
    unique={}
    for r in all_records:unique.setdefault(r['history'],r)
    meta=json.loads((SOURCE/'manifest.json').read_text());env=torch.load(SOURCE/meta['environment']['file'],weights_only=True)
    counts=env['hand_counts'].numpy();d=env['d'];rng=np.random.default_rng(202612010510);added=[]
    for last in sorted({r['last'] for r in all_records if r['last']<=26}):
        for fam,target in (('train',48),('valid',16)):
            existing={r['source_history'] for r in rows if r['last']==last and r['family']==fam and r['kind']=='original'}
            bank=[r for h,r in unique.items() if r['last']==last and family(h)==fam and h not in existing]
            rng.shuffle(bank);bank=bank[:max(0,target-len(existing))]
            for r in bank:
                assert r['actor']==0,'Current six/eight-ply frontier is actor canonical'
                q=dict(r,family=fam,kind='original',source_history=r['history'],donor_history=r['history'],collection='expanded')
                added.append(q)
                if fam=='valid':continue
                donors=[z for z in all_records if z['last']==last and family(z['history'])=='train' and
                    z['history']!=r['history'] and z['condition_seat']==r['condition_seat'] and z['actor']==r['actor']]
                if not donors:continue
                distance=np.array([np.abs(counts[z['condition_hand']]-counts[r['condition_hand']]).sum() for z in donors])
                best=np.flatnonzero(distance==distance.min());donor=donors[int(rng.choice(best))]
                # Keep the augmentation within two exchanged cards when possible.
                if distance.min()>4:continue
                for kind in ('x','y'):
                    x=donor['x'] if kind=='x' else r['x'];y=donor['y'] if kind=='y' else r['y']
                    if float((x@d*y).sum())<=1e-20:continue
                    added.append(dict(q,x=x,y=y,kind=kind,donor_history=donor['history'],donor_hand_distance=int(distance.min())))
    for i,r in enumerate(added):r['id']=len(rows)+i
    save(OUT/'inputs_expanded.pt',rows+added);final=inputs(OUT/'inputs_expanded.pt')
    atomic(OUT/'expanded_inputs.json',dict(before=len(inputs()),after=len(final),new_unique=len(final)-len(inputs()),
        proposed_added=len(added),additional_claims=sorted({r['last'] for r in added}),
        desired_originals_per_early_claim=dict(train=48,valid=16),
        extra_kind=dict(Counter(r['kind'] for r in added)),same_claim_only=True,
        original_inputs_unchanged=True))
    print((OUT/'expanded_inputs.json').read_text())

if __name__=='__main__':main()
