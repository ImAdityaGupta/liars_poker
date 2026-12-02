"""Summarize complete fitting arms before choosing the isolated policy branch."""
from collections import Counter
import json,math,hashlib
import torch
from scripts.pbs_six_frontier_study import OUT,atomic

def main():
    visits=torch.load(OUT/'expanded/frontiers.pt',weights_only=False)
    frequency=Counter(r['last'] for r in visits)
    names=['e65536_u512_warm','e65536_u512_fresh','e65536_u512_warm_originals']
    reports={name:json.loads((OUT/f'fits/{name}/report.json').read_text()) for name in names}
    reference={r['claim']:r['baseline'] for r in reports[names[0]]['claims']}
    weight=sum(frequency[k] for k in reference);summaries=[]
    original_weighted=math.sqrt(sum(frequency[k]*reference[k]['weighted_rmse']**2 for k in reference)/weight)
    original_macro=sum(reference[k]['weighted_rmse'] for k in reference)/len(reference)
    for name,report in reports.items():
        selected={r['claim']:r['selected'] for r in report['claims']}
        weighted=math.sqrt(sum(frequency[k]*selected.get(k,reference[k])['weighted_rmse']**2 for k in reference)/weight)
        macro=sum(selected.get(k,reference[k])['weighted_rmse'] for k in reference)/len(reference)
        path=OUT/f'fits/{name}/model.pt'
        summaries.append(dict(name=name,weighted_rmse=weighted,macro_mean_rmse=macro,
            reduction_percent=100*(1-weighted/original_weighted),changed_claims=report['changed_claims'],
            training_mix=report['training_mix'],model=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    best=min(summaries,key=lambda r:r['weighted_rmse'])
    warm=summaries[0]
    # Prefer the intended warm augmented recipe unless another whole-bank
    # recipe has at least a2% validation advantage. Independent policy scoring follows.
    selected=best if best['weighted_rmse']<.98*warm['weighted_rmse'] else warm
    result=dict(original_weighted_rmse=original_weighted,original_macro_mean_rmse=original_macro,
        covered_frontier_fraction=weight/len(visits),claims=len(reference),arms=summaries,selected=selected,
        rule='Choose a whole bank; prefer warm augmented unless another improves weighted validation RMSE by at least2%.',
        caveat='Validation selects the bank. This does not establish playing strength; fresh full-policy scoring is required.')
    atomic(OUT/'matrix_selection.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':main()
