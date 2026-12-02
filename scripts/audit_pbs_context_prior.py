"""CPU-only check of claim coverage and prior drift, without touching jobs."""
import hashlib
import torch
from scripts.run_pbs_context_research import OUT,LAB,atomic
torch.set_num_threads(1)

def run():
    original=torch.load(OUT/'multirange/dense.pt',map_location='cpu',weights_only=False)['state']
    base=(original['call_utility']+original['correction']).clamp(-1,1)
    rows=torch.load(LAB/'matrix_refit_20261125/frontier_rows.pt',map_location='cpu',weights_only=False)
    rows+=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    train=[r for r in rows if int(hashlib.sha256(str(r['history']).encode()).hexdigest()[:8],16)%5!=0]
    claims=sorted({r['last'] for r in train});unseen=sorted(set(range(len(base)))-set(claims))
    result=dict(training_rows=len(train),training_histories=len({r['history'] for r in train}),
        training_claims=claims,unseen_claims=unseen,models={})
    for tag in ('independent','small_lr','broader','anchored'):
        for path in sorted((OUT/tag).glob('*.pt')):
            item=torch.load(path,map_location='cpu',weights_only=False);state=item['state']
            if item['kind']=='dense':m=(state['call_utility']+state['correction']).clamp(-1,1)
            elif 'experts' in state:m=state['experts'].clamp(-1,1).mean(1)
            else:continue
            result['models'][tag+'/'+path.stem]=dict(step=item['step'],
                observed_claim_matrix_change_rms=float((m[claims]-base[claims]).square().mean().sqrt()),
                unseen_claim_matrix_change_rms=float((m[unseen]-base[unseen]).square().mean().sqrt()) if unseen else None)
    atomic(OUT/'prior_audit.json',result);print(result)

if __name__=='__main__':run()
