"""Summarize verified fitting reports without loading any GPU tensors."""
from pathlib import Path
import json, math

DATA=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201/reports'

def main():
    profile=json.loads((DATA/'data_profile.json').read_text())
    frequency={int(k):v for k,v in profile['source_claim_visits'].items()}
    summaries=[]
    for kind in ('warm','fresh','warm_originals'):
        p=DATA/f'fits/e65536_u512_{kind}/report.json'
        if not p.exists():continue
        report=json.loads(p.read_text());rows=report['claims'];mass=sum(frequency[r['claim']] for r in rows)
        metrics={}
        for metric in ('weighted_rmse','fit_rmse','actor_rmse','other_rmse'):
            values={stage:math.sqrt(sum(frequency[r['claim']]*r[stage][metric]**2 for r in rows)/mass)
                    for stage in ('baseline','selected')}
            metrics[metric]=dict(values,reduction_percent=100*(1-values['selected']/values['baseline']))
        summaries.append(dict(arm=kind,seconds=report['seconds'],claims=len(rows),
            changed=sum(r['changed'] for r in rows),validation_histories=sum(r['valid'] for r in rows),
            frontier_coverage=mass/sum(frequency.values()),
            selected_at_last_step=sum(r['best_step']==report['steps'] for r in rows),metrics=metrics))
        regions=[]
        for name,lo,hi in (('High cards and pairs',0,11),('Two pairs',12,26),
                           ('Trips',27,32),('Full houses',33,62),('Quads',63,68)):
            subset=[r for r in rows if lo<=r['claim']<=hi]
            if not subset:continue
            fm=sum(frequency[r['claim']] for r in subset)
            old,new=[math.sqrt(sum(frequency[r['claim']]*r[stage]['weighted_rmse']**2 for r in subset)/fm)
                     for stage in ('baseline','selected')]
            regions.append(dict(region=name,claims=len(subset),frontier_share_percent=100*fm/sum(frequency.values()),
                original_rmse=old,refit_rmse=new,reduction_percent=100*(1-new/old),
                validation_histories=sum(r['valid'] for r in subset)))
        summaries[-1]['regions']=regions
    result=dict(arms=summaries,note='Claim-frequency weighting; equal held-out histories within each claim. Validation was used for selection.')
    diagnostic=DATA/'fit_generalization_diagnostics.json'
    if diagnostic.exists():
        z=json.loads(diagnostic.read_text());cats=('training_original','training_augmented','validation')
        cc=[int(c) for c,r in z['claims'].items() if all(k in r for k in cats)]
        mass=sum(frequency[c] for c in cc)
        result['matched_claim_generalization']=dict(claims=len(cc),frontier_coverage=mass/sum(frequency.values()),
            categories={k:{stage:math.sqrt(sum(frequency[c]*z['claims'][str(c)][k][stage]**2 for c in cc)/mass)
                for stage in ('original_rmse','refitted_rmse')} for k in cats},
            note='Identical claim-frequency weighting across categories, equal distinct PBS weight within each claim. Different histories within claims still have different ranges; this is descriptive, not a pure causal estimate of overfitting.')
    (DATA/'fit_review.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
