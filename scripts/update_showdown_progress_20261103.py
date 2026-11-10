"""Reconcile saved scores and the 3 November live status; no remote actions."""
import json
from pathlib import Path
import re


def percent(value,interval):
    return f'{100*value:.4f}% [{100*interval[0]:.4f}, {100*interval[1]:.4f}]'


def main():
    path=Path('docs/explainers/showdown_rank6_progress.md')
    text=path.read_text(encoding='utf-8')
    saved=json.loads(Path('docs/data/showdown_archived_scores_20261103.json').read_text())
    rows=[(4,5,'Parked; control O4 at 40,000',saved['forks']['artifacts/showdown_rank6_hybrid45_20261031/4v5-control/sampled_evaluation/00040000i/summary.json']),
          (5,4,'Parked; hybrid O4 at 37,000',saved['forks']['artifacts/showdown_rank6_hybrid45_20261031/5v4-hybrid/sampled_evaluation/00037000i/summary.json']),
          (5,5,'Training; hybrid O4 at 32,000',json.loads(Path('docs/data/showdown_55_32000_20261103.json').read_text()))]
    for p1,p2,status,r in rows:
        # p_first is the attacker's P1 win, p_second its P2 win.
        wins=[1-r['p_second'],1-r['p_first']]
        cis=[[1-hi,1-lo] for lo,hi in reversed(r['seat_ci95'])]
        assert abs(1-sum(wins)-r['exploitability_estimate'])<1e-9
        line=f'| {p1} | {p2} | {status} | {percent(wins[0],cis[0])} | {percent(wins[1],cis[1])} | '
        line+=f"{100*r['exploitability_estimate']:.3f}% [{100*r['low']:.3f}%, {100*r['high']:.3f}%] | Direct D1 |"
        text,n=re.subn(rf'^\| {p1} \| {p2} \|.*$',lambda _:line,text,flags=re.M);assert n==1
    text=text.replace('Frozen hybrid25k; meta refinement ongoing','Frozen hybrid25k; meta parked after round7')
    for seat in (1,2):
        r=saved['meta'][f'artifacts/showdown_2v5_meta_20261031/evaluations/p{seat}_07/summary.json']
        line=f"| P{seat} | Own D1 | 7 | {percent(r['win_rate'],[r['low'],r['high']])} |"
        text,n=re.subn(rf'^\| P{seat} \| Own D1 \|.*$',lambda _:line,text,flags=re.M);assert n==1
    text=text.replace('Both seats have rounds5--8 queued after the separate8k-solve comparison. New rounds continue the original2k meta line and retain the full growing menu. [Meta dashboard](http://localhost:18807).',
        'Meta training is paused. Round7 playable policies for both seats are backed up on the laptop; unfinished P2 round8 is not a completed policy. The optimized-start rows above retain their older candidate3 measurements and are not round7 results. [Verified backup](../experiments/showdown_rank6/2026-11-03_04-21-09_compact_backup_and_gpu_plan.md).')
    text=text.replace('**2v5 meta update:**','**2v5 meta update (3 November):**')
    text=text.replace('The current machines run5v5 alone,5v4/4v5 alternating, and2v5 meta refinement.',
        'The retained machines run5v5 alone and PBS research. 2v5 meta is paused; the forks VM has been retired after verified backup.')
    start=text.index('**Current schedule (1 November):**')
    end=text.index('The historical4v4 policies',start)
    text=text[:start]+'''**Current schedule (3 November, 22:23 UTC):**

- **18805 / VM55757575:** 5v5 only, 8M intended edges/update, O4 and
  1,048,576-game/seat evaluation every2,000 updates. Latest completed32k;
  next publication34k. GPU observed98% busy,24GiB free.
- **Former18806:** 4v5 forks and5v4 parked; VM retired after verified laptop
  backup. Selected control40k and5v4@37k policies retained.
- **VM58333403:** 2v5 meta paused; GPU now runs the PBS18 research comparison.
  No new six-rank meta rounds are queued.

'''+text[end:]
    text=re.sub(r'Latest table refresh:.*?\n',
        'Latest table refresh: **3 November 22:23 UTC**. Updated5v5@32k from the live VM, '
        '4v5 control40k and5v4@37k from verified archives, and both round7 meta D1 scores below. '
        'Other rows retain their previous references. '
        '[5v5 evidence](../data/showdown_55_32000_20261103.json), '
        '[archived scores](../data/showdown_archived_scores_20261103.json).\n',text,count=1)
    text=text.replace('The fourteen non-4v4 evaluated allocations','The fifteen non-4v4 evaluated allocations')
    text=text.replace('4,194,304 games/seat for3v2 and1,048,576 for the others.',
        '4,194,304 games/seat for3v2 and the4v5 control, and1,048,576 for the others.')
    header='''**3 November 22:23 UTC:** current schedule and table refreshed. 5v5 is running
toward34k; completed32k D1 gap **6.470% [6.398%, 6.542%]**. 4v5 control40k:
**4.420%**; parked5v4@37k: **4.020%**. Both2v5 meta round7 own-D1 scores
are now listed below. Forks VM retired; its selected policies and meta policies
have verified laptop backups. Older dated notes below are historical.

**PBS research is a separate four-rank, ordinary18-claim game**, not a new
six-rank2v2 score. [Convergence audit](../experiments/showdown_rank6/2026-11-03_15-49-25_pbs18_convergence_audit.md),
[deployment comparison](../experiments/showdown_rank6/2026-11-03_18-00-17_pbs18_search_deployment_comparison.md),
[bootstrap results](../experiments/showdown_rank6/2026-11-03_18-10-00_pbs18_bootstrapped_value_learning.md),
[sampled per-action comparison now running](../experiments/showdown_rank6/2026-11-03_22-20-45_pbs18_sampled_per_action_resolving.md).

'''
    text=text.replace('# Showdown: six-rank progress tracker\n\n','# Showdown: six-rank progress tracker\n\n'+header,1)
    path.write_text(text,encoding='utf-8')
    for line in text.splitlines():
        if any(line.startswith(f'| {a} | {b} |') for a,b in ((4,5),(5,4),(5,5))) or '| Own D1 | 7 |' in line:print(line)


if __name__=='__main__':main()
