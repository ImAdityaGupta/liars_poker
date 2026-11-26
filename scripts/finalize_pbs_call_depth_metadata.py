"""Align reused-score summaries with their prefix and clarify timing scope."""
import json,math,statistics
from pathlib import Path
out=Path('artifacts/pbs_call_depth_eval_20261115')
path=out/'games_depth2.json';r=json.loads(path.read_text());n=r['games_per_seat']
source=json.loads(Path(r['reused_from']).read_text())
r['timing_games_per_seat']=source['games_per_seat']
r['timing_note']='Times and query count belong to the saved 1024-per-seat source; scoring used only the matching 256-per-seat prefix.'
r['controls']=[s[:n] for s in source['controls']]
for s,a in zip(r['seats'],r['scores']):
    mean=statistics.mean(a);var=statistics.variance(a);se=math.sqrt(var/n)
    s.update(games=n,trajectories=n,win_percent=100*mean,variance=var,standard_error=se,
        ci95=[100*max(0,mean-1.96*se),100*min(1,mean+1.96*se)],integrated_terminal_variance=statistics.mean(v*(1-v) for v in a))
r['gap_percent']=100-sum(s['win_percent'] for s in r['seats'])
radius=196*math.sqrt(sum(s['standard_error']**2 for s in r['seats']))
r['gap_ci95']=[r['gap_percent']-radius,r['gap_percent']+radius]
path.write_text(json.dumps(r,indent=2))
events=[json.loads(line) for line in (out/'events.jsonl').read_text().splitlines()]
queries=sum(e['queries'] for e in events if e.get('kind')=='claim_order_search')
path=out/'games_depth4.json';four=json.loads(path.read_text())
four.setdefault('resumed_segment_search_queries',four['search_queries']);four['search_queries']=queries
four['timing_note']='Total seconds include both segments, a 27.1-second probe pause and a rebuilt opening; solve_seconds/opening_seconds describe the resumed segment.'
path.write_text(json.dumps(four,indent=2))
path=out/'results.json';result=json.loads(path.read_text())
result['depth2']['timing_games_per_seat']=r['timing_games_per_seat']
result['depth4'].update(search_queries=queries,resumed_trajectories_per_seat=four['resumed_trajectories_per_seat'],timing_games_per_seat=n)
path.write_text(json.dumps(result,indent=2))
print(json.dumps(dict(complete=True,trajectories_per_seat=n,later_queries=queries,score_arrays_unchanged=True)))
