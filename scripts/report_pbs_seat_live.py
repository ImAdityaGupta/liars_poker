"""Read-only result and observed search-timing summary; no GPU work."""
import argparse,json,statistics
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    root=Path(a.out);events=[]
    with (root/'events.jsonl').open() as f:
        for line in f:
            try:events.append(json.loads(line))
            except ValueError:pass
    def summary(rows):
        values=[r['seconds'] for r in rows]
        return dict(n=len(rows),median_seconds=statistics.median(values) if values else None,
            minimum_seconds=min(values,default=None),maximum_seconds=max(values,default=None),
            examples=rows[:8])
    by={}
    for e in events:
        if e['kind']=='claim_order_search':
            k=e.get('queries',0);seconds=e['search_seconds'];source='evaluation'
        elif e['kind']=='collection_group':
            k=e['roots'];seconds=e['seconds'];source='collection'
        else:continue
        last=e['last'];bucket='early' if last<20 else 'middle' if last<52 else 'late'
        key=f'{source}/{bucket}/'+('single' if k==1 else 'multiple')
        by.setdefault(key,[]).append(dict(last=last,roots=k,seconds=seconds,
            depth=e.get('depth'),updates=e.get('updates'),batch=e.get('batch'),round=e.get('round')))
    print(json.dumps(dict(timings={k:summary(v) for k,v in by.items()},
        openings=[{k:e.get(k) for k in ('round','seconds','updates','depth')} for e in events if e['kind']=='collection_opening'],
        event_count=len(events)),indent=2))


if __name__=='__main__':main()
