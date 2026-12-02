"""CPU distribution audit after refitting, using actual saved-average games."""
from collections import Counter,defaultdict
import json,math
import torch
from scripts.pbs_six_frontier_study import OUT,atomic

def summarize(folder,trained,used):
    rows=torch.load(folder/'frontiers.pt',map_location='cpu',weights_only=False)
    meta=json.loads((folder/'collection.json').read_text());n=meta['games']
    byclaim=Counter(r['last'] for r in rows);bygroup=Counter(r['group'] for r in rows)
    # Each collector uses128 games conditioned on one sampled private hand.
    # Treat those groups as clusters; ordinary game-IID errors would be too small.
    groups=(n+127)//128
    rates=torch.tensor([bygroup[g]/min(128,n-g*128) for g in range(groups)],dtype=torch.float64)
    mean=len(rows)/n;se=float(rates.std(unbiased=True)/math.sqrt(groups))
    result=dict(games=n,frontier_visits=len(rows),frontier_percent=100*mean,
        cluster_ci95=[100*(mean-1.96*se),100*(mean+1.96*se)],groups=groups,
        claim_visits=dict(byclaim),plies=dict(Counter(r['history'].bit_count() for r in rows)),
        fitted_claim_coverage_percent=100*sum(r['last'] in trained for r in rows)/max(1,len(rows)),
        previously_used_history_percent=100*sum(r['history'] in used for r in rows)/max(1,len(rows)),
        low_claim_frontier_percent=100*sum(r['last']<=11 for r in rows)/max(1,len(rows)))
    return result,byclaim

def main():
    train=torch.load(OUT/'inputs_expanded.pt',map_location='cpu',weights_only=False)
    used={r[k] for r in train for k in ('source_history','donor_history')}
    selection=json.loads((OUT/'matrix_selection.json').read_text())['selected']
    fit=json.loads((OUT/'fits'/selection['name']/'report.json').read_text())
    trained={r['claim'] for r in fit['claims']}
    a,ac=summarize(OUT/'expanded',trained,used)
    b,bc=summarize(OUT/'refit_collection',trained,used)
    difference=b['frontier_percent']-a['frontier_percent']
    # Both collectors used the same RNG seed, but paths consume different
    # numbers of draws. Groups are not a valid paired design, nor can their
    # cross-run covariance be assumed zero. Sum the SE bounds conservatively.
    half=sum((r['cluster_ci95'][1]-r['cluster_ci95'][0])/2 for r in (a,b))
    tv=.5*sum(abs(ac[c]/sum(ac.values())-bc[c]/sum(bc.values())) for c in set(ac)|set(bc))
    result=dict(source=a,refitted=b,frontier_difference_pp=difference,
        difference_ci95=[difference-half,difference+half],
        difference_method='Conservative sum of cluster standard-error bounds; cross-run covariance is unknown because the same RNG seed consumes draws differently.',
        claim_distribution_total_variation=tv,
        note='Actual self-play under each saved average, stopped at its explicit opening frontier. Conditional on private-hand groups of128. No GPU or later solves. This describes distribution shift, not strength.')
    atomic(OUT/'frontier_distribution_change.json',result)
    print(json.dumps({k:({kk:vv for kk,vv in v.items() if kk!='claim_visits'} if isinstance(v,dict) else v)
                      for k,v in result.items()},indent=2))

if __name__=='__main__':main()
