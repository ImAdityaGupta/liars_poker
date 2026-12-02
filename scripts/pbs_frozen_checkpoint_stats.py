"""Read-only reporting of complete matrix prefixes (including queued 192).

The immutable scorer predates the added 192 checkpoint. This adapter uses
its same estimator without changing sampling, saved records, or the solver.
"""
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics


def stat(values):
    n=len(values);mean=statistics.fmean(values)
    half=1.96*statistics.stdev(values)/math.sqrt(n) if n>1 else None
    return dict(n=n,win_percent=100*mean,half_pp=None if half is None else 100*half,
        ci95=None if half is None else [100*(mean-half),100*(mean+half)])


@lru_cache(maxsize=64)
def completed_prefix(folder,n):
    rows=[]
    for seat in (0,1):
        pool=[json.loads((Path(folder)/'records'/f'p{seat+1}_{i:07d}.json').read_text()) for i in range(n)]
        assert [r['index'] for r in pool]==list(range(n))
        assert all(r['seat']==seat for r in pool)
        rows.append(pool)
    scores=[stat([r['controlled'] for r in rs]) for rs in rows]
    raw=[stat([r['score'] for r in rs]) for rs in rows]
    low=[stat([r['score']+r['controls'][0] for r in rs]) for rs in rows]
    mean=sum(s['win_percent'] for s in scores)/2
    half=math.hypot(*(s['half_pp'] for s in scores))/2
    return dict(scored_per_seat=n,scores=scores,raw=raw,control256=low,
        balanced=mean,ci95=[mean-half,mean+half],half_pp=half,
        precision_met=n>=256 and half<=.5 and all(s['half_pp']<=.75 for s in scores))


def with_192_checkpoint(pair,out):
    if pair['left']!='G0' or pair['scored_per_seat']>=192 or min(pair['completed'])<192:
        return pair
    return dict(pair,**completed_prefix(str(Path(out)/'matches'/f"{pair['left']}__{pair['right']}"),192))
