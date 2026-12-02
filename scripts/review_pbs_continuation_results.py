"""Read-only CPU review of saved fits, timings, data and scores; no GPU work."""
import json
import math
import statistics
import time
import torch
from scripts.pbs_continuation_study import OUT, read, atomic


def average(rows, key):
    values = [r[key] for r in rows if r and key in r]
    return statistics.mean(values) if values else None


def summarize(rows):
    rows = [r for r in rows if r]
    if not rows:
        return None
    return dict(n=len(rows),mean_claim_rmse=average(rows,'weighted_rmse'),
                pooled_rmse=math.sqrt(statistics.mean(r['weighted_rmse']**2 for r in rows)),
                actor_rmse=average(rows,'actor_rmse'),other_rmse=average(rows,'other_rmse'),
                inner_gap_mean=average(rows,'inner_gap_mean'))


def main():
    torch.set_num_threads(1)
    manifest=read(OUT/'data/manifest.json'); fits={}; raw={}
    for count in (128,512):
        for arm in ('dense','game'):
            folder=OUT/f'fit{count}/{arm}'
            if not read(OUT/f'tasks/fit_{count}_{arm}.json').get('complete'):
                continue
            rows=[]
            for claim in range(3,68):
                item=torch.load(folder/f'claim_{claim:02d}.pt',map_location='cpu',weights_only=False)
                rows.append(dict(claim=claim,selected_step=item['best']['step'],
                                 validation_64=item['best']['metrics'],validation_256=item['validation_256'],
                                 test=item['test']))
            key=f'{count}_{arm}';raw[key]=rows
            fits[key]=dict(validation_64=summarize([r['validation_64'] for r in rows]),
                           validation_256=summarize([r['validation_256'] for r in rows]),
                           real_test=summarize([r['test'] for r in rows if manifest['claims'][str(r['claim'])]['empirical_histories']>=8]),
                           selected_step_counts={str(s):sum(r['selected_step']==s for r in rows) for s in sorted({r['selected_step'] for r in rows})},
                           buckets={})
            for lo,hi in ((3,17),(18,35),(36,53),(54,67)):
                rr=[r for r in rows if lo<=r['claim']<=hi]
                fits[key]['buckets'][f'{lo}-{hi}']=dict(validation=summarize([r['validation_256'] for r in rr]),
                                                               real_test=summarize([r['test'] for r in rr if manifest['claims'][str(r['claim'])]['empirical_histories']>=8]))
    comparisons={}
    for count in (128,512):
        d=raw.get(f'{count}_dense');g=raw.get(f'{count}_game')
        if not d or not g:continue
        comparisons[str(count)]={}
        for split in ('validation_256','test'):
            pairs=[(a,b) for a,b in zip(d,g) if a[split] and b[split] and (split!='test' or manifest['claims'][str(a['claim'])]['empirical_histories']>=8)]
            comparisons[str(count)][split]=dict(n=len(pairs),game_better=sum(b[split]['weighted_rmse']<a[split]['weighted_rmse'] for a,b in pairs),
                worst_game=[dict(claim=a['claim'],dense=a[split]['weighted_rmse'],game=b[split]['weighted_rmse']) for a,b in sorted(pairs,key=lambda ab:ab[1][split]['weighted_rmse']-ab[0][split]['weighted_rmse'],reverse=True)[:5]])
    tasks={p.stem:read(p)['seconds'] for p in sorted((OUT/'tasks').glob('*.json'))}
    data={str(k):len(list((OUT/f'data/c{k:02d}/labels').glob('*.pt'))) for k in range(3,68)}
    scores={str(p.relative_to(OUT)):read(p) for p in OUT.glob('policy*/*/n*/result.json')}
    precision={str(p.relative_to(OUT)):read(p) for p in OUT.glob('policy*/*/precision/result.json')}
    stability={str(p.parent.name):read(p) for p in OUT.glob('data/c*/stability.json')}
    result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),fits=fits,comparisons=comparisons,tasks_seconds=tasks,
                saved_labels=sum(data.values()),labels_by_claim=data,queue=read(OUT/'queue.json'),collection=read(OUT/'collection.json'),
                scores=scores,precision=precision,stability=stability,fit_rows=raw)
    atomic(OUT/'review_20261127.json',result)
    print(json.dumps({k:v for k,v in result.items() if k in ('utc','fits','comparisons','tasks_seconds','saved_labels','stability')},allow_nan=False))


if __name__=='__main__':main()
