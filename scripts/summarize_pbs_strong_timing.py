"""Component projection from measured probes and recent actual round workloads."""
import argparse,json,statistics
from pathlib import Path


def main(a):
    out=Path(a.out);rounds=[];current=None
    for line in (Path(a.source)/'events.jsonl').read_text().splitlines():
        e=json.loads(line);kind=e.get('kind')
        if kind=='collection_start':current=dict(episodes=e['episodes'],groups=[])
        elif current is not None and kind=='collection_opening':current['opening']=e['seconds']
        elif current is not None and kind=='collection_group':current['groups'].append(e)
        elif current is not None and kind=='round_complete':
            current['round']=e['round'];current['actual_collection']=e['collection']['seconds'];current['fit_seconds']=e['fit']['seconds']
            rounds.append(current);current=None
    rounds=rounds[-5:];assert rounds
    probes={str(q):json.loads((out/f'region{q}.json').read_text()) for q in (10,35,54,62)}
    opening=json.loads((out/'opening.json').read_text());rows=[]
    for r in rounds:
        later=0.;by_region={str(q):0. for q in (10,35,54,62)}
        for g in r['groups']:
            q='10' if g['last']<23 else '35' if g['last']<48 else '54' if g['last']<60 else '62'
            cost=g['seconds']*probes[q]['measured_ratio'];by_region[q]+=cost;later+=cost
        for episodes in sorted(set((r['episodes'],4096,8192))):
            scale=episodes/r['episodes'];low=opening['projected4096_seconds']+later*scale
            high=max(opening['projected4096_seconds'],r['opening']*8)+later*scale
            rows.append(dict(source_round=r['round'],source_episodes=r['episodes'],episodes=episodes,
                             collection_minutes_low=low/60,collection_minutes_high=high/60,
                             round_minutes_low=(low*1.6+60)/60,round_minutes_high=(high*1.6+60)/60,
                             later_seconds_by_region=by_region))
    def mean_for(episodes):
        items=[r for r in rows if r['episodes']==episodes]
        return {key:statistics.mean(r[key] for r in items) for key in ('collection_minutes_low','collection_minutes_high','round_minutes_low','round_minutes_high')}
    result=dict(rounds=rows,source_rounds=[r['round'] for r in rounds],estimates={str(n):mean_for(n) for n in (4096,8192)},
                caveats=['Unchanged visitation and batched workload assumed, not a measured full new round.',
                         'Includes query budget50% and replay refresh10%, with1min fitting allowance; actual caps may stop labelling sooner.',
                         'Existing group timings include graph construction; measured ratios use tuned batches.',
                         'Latest152k proposal can change B trees; throughput tested, visitation still from previous74k-guided run.',
                         'Evaluation is additional. The first cold rounds can have very different numbers of surviving trajectories.'])
    (out/'projection.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['estimates'],indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True);main(p.parse_args())
