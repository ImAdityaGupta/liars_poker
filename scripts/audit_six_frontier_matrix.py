"""CPU-only integrity and movement audit of the selected fitted bank."""
import json,hashlib
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic

def main():
    torch.set_num_threads(4)
    selected=json.loads((OUT/'matrix_selection.json').read_text())['selected']
    meta=json.loads((SOURCE/'manifest.json').read_text())
    env=torch.load(SOURCE/meta['environment']['file'],map_location='cpu',weights_only=True)
    old=env['experts'].float();new=torch.load(selected['model'],map_location='cpu',weights_only=False)['experts'].float()
    assert old.shape==new.shape and torch.isfinite(new).all() and new.abs().max()<=1
    changed=set(selected['changed_claims'])
    for k in range(len(old)):
        if k not in changed:assert torch.equal(old[k],new[k]),f'Unexpected change at claim{k}'
    w=env['d'].float();w/=w.sum();rows=[]
    for k in sorted(changed):
        delta=new[k]-old[k]
        sep=lambda z:float(((z-z.mean((0,1),keepdim=True)).square()*w).sum((2,3)).mean().sqrt())
        rows.append(dict(claim=k,deal_weighted_change_rmse=float((delta.square()*w).sum((2,3)).mean().sqrt()),
            max_abs_change=float(delta.abs().max()),old_expert_spread=sep(old[k]),new_expert_spread=sep(new[k])))
    result=dict(shape=list(new.shape),changed_claims=len(changed),unchanged_claims_verified=len(old)-len(changed),
        finite_and_bounded=True,rows=rows,note='Matrix-entry movement, not a prediction-error or playing-strength metric.')
    atomic(OUT/'matrix_audit.json',result)
    print(json.dumps(dict(changed_claims=len(changed),unchanged_claims_verified=len(old)-len(changed),
        largest_changes=sorted(rows,key=lambda r:r['deal_weighted_change_rmse'],reverse=True)[:8]),indent=2))

if __name__=='__main__':main()
