"""Summarize persisted later-solve timings without loading any policy arrays."""
import json,statistics
from pathlib import Path

OUT=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201'

def summary(rows):
    durations=sorted(r['seconds'] for r in rows)
    return dict(unique_solves=len(rows),sum_recorded_seconds=sum(durations),
        median_seconds=statistics.median(durations),p90_seconds=durations[int(.9*(len(durations)-1))],
        largest_seconds=max(durations),mean_edges=statistics.mean(r['edges'] for r in rows))

def main():
    groups={};bad=0
    for p in (OUT/'plan_cache').glob('*/*/*/complete.json'):
        try:
            r=json.loads(p.read_text());m=r['metrics'];seconds=float(m['seconds'])
            history=int(p.parent.name)
            groups.setdefault(p.parents[2].name,[]).append(dict(seconds=seconds,edges=m['edges'],
                latest_claim=history.bit_length()-1,anchor_ply=history.bit_count()))
        except (OSError,ValueError,KeyError):bad+=1
    output={}
    for name,rows in groups.items():
        regions={}
        for title,lo,hi in (('claim_before_two_pair',-1,11),('two_pair',12,26),('trips',27,32),('full_house',33,62),('quads',63,68)):
            rr=[r for r in rows if lo<=r['latest_claim']<=hi]
            if rr:regions[title]=summary(rr)
        output[name]=dict(**summary(rows),regions=regions)
    result=dict(policies=output,unreadable_or_missing_metrics=bad,
        note='Stored cold-build timing per unique cached later plan, shared across panels and top-ups. Sum is not evaluation wall time and excludes cache hits, exact prefix integration and I/O. Counts may increase while evaluation is active.',
        implementation='Trajectory scoring and hand integration are batched. RegularizedPolicy.block still constructs independent adaptive later solves serially; increasing the outer trajectory batch alone does not batch those solves. Label teachers use a separate shared-topology batched engine.')
    (OUT/'search_cost_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
