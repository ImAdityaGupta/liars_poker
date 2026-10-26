"""Reconcile completed V scores and exact opening frequencies into its report."""
import argparse,json
from pathlib import Path

def main(a):
    results=json.loads(a.results.read_text(encoding='utf-8-sig'))
    behavior=json.loads(a.behavior.read_text(encoding='utf-8-sig'))
    lines=['## Completed comparison and opening behavior','',
        'All three V arms completed. The hybrid queue remains paused. Scores below use real payoffs, 65,536 deals per matchup, and the same evaluation stream. Brackets are 95% game-sampling CIs.','',
        '| Policy | P1 vs own fresh D1 | P1 vs B | P1 vs J |',
        '| --- | ---: | ---: | ---: |']
    for name in behavior['policies']:
        def fmt(key):
            m=results[name]['metrics'][key]
            return f"{100*m['win']:.3f}% [{100*m['ci95'][0]:.3f}, {100*m['ci95'][1]:.3f}]"
        lines.append('| '+name+' | '+' | '.join(fmt(k) for k in ('fresh_D1','B','J'))+' |')
    lines+=['','### Exact opening family frequencies','',
        'These are claimed families, not the family of cards held. Frequencies are calculated from the saved policy weighted by the actual marginal deal distribution. They have no rollout-sampling CI; differences across training seeds were not tested.','',
        '![Opening family frequencies, changes relative to lambda zero, and individual high-card/pair claims](../../figures/cfr69_v_opening_behavior.png)','',
        '| Policy | High card | Pair | Two pair | Trips | Full house | Quads |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name,p in behavior['policies'].items():
        lines.append('| '+name+' | '+' | '.join(f'{100*v:.3f}%' for v in p['family_mass'])+' |')
    lines+=['','### Interpretation','',
        '- Half weakening increases high-card openings from **1.948% to 8.343%** (+6.395 percentage points). Pair openings decrease by 1.648 points; two-pair and trips openings decrease by 2.644 and 2.106 points respectively.',
        '- Full weakening increases high-card openings to **46.285%**, close to B\'s **48.383%**. The large individual-claim change is high 6: it accounts for about 30% of all openings under full weakening. Similar family totals do not establish identical hand-conditioned strategies.',
        '- This supports the narrower claim that calibrating responder continuation values can substantially change early bidding. It is consistent with the fixed-B-suffix explanation for M\'s behavior, but does not establish that these lower openings are closer to equilibrium or that whole games become longer.',
        '- In this fixed-menu screen the behavioral change trades off against fresh-D1 robustness. Relative to lambda zero, lambda 0.5 changes own-D1 P1 win by **-0.692 pp [-1.015, -0.368]**; lambda 1 changes it by **-1.462 pp [-1.850, -1.073]**. Both improve point estimates against B/J. A fresh-responder V meta series could have different dynamics; it has not been run here.',
        '- The plot\'s bottom panel separates individual high-card and pair claims. The top two panels include all 69 claims, including very small full-house/quads frequencies.',
        '',
        'Raw opening summary: [JSON](../../figures/cfr69_v_opening_behavior.json). Reproducible plotting: `scripts/analyze_cfr69_v_openings.py`; dashboard uses the same claim-family definitions. No new games were required for the behavior analysis.','']
    text=a.report.read_text(encoding='utf-8')
    text=text.split('\n## Completed comparison and opening behavior')[0]
    text=text.replace('Status: correctness checks and smoke evaluation passed; production control evaluations are running on the existing RTX 5090.',
        'Status: all three solves and evaluations completed on the existing RTX 5090; opening-behavior figures and final scores are below.')
    text=text.replace('Production then advanced to pure-B control evaluation with 65,536 games per matchup. Final policy comparisons are pending; live results are written to the dashboard and `results.md` as each evaluation completes.',
        'Production completed the controls and all three V policies with 65,536 games per matchup. The final results and behavior analysis follow.')
    a.report.write_text(text.rstrip()+'\n\n'+'\n'.join(lines),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('results','behavior','report'):p.add_argument('--'+key,type=Path,required=True)
    main(p.parse_args())
