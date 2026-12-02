"""Read-only historical opening control; no new GPU computation."""
import json, urllib.request
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_frontier_20261201'

def main():
    with urllib.request.urlopen('http://localhost:18114/api',timeout=30) as f:
        state=json.load(f)
    # Later production runs may include inherited telemetry. Deduplicate by update.
    historical={}
    for run in state['runs']:
        if not run['tag'].startswith('production'):continue
        for r in run['history']:
            if 2580<=r['update']<=2780:historical[r['update']]=r
    control=[historical[k] for k in sorted(historical)]
    assert control,'No historical original-M control found'
    (OUT/'historical_opening_control.json').write_text(json.dumps(dict(
        source='Read-only production dashboard telemetry',rows=control),indent=2))
    path=OUT/'reports/branches/warm_refit/training.jsonl'
    branch=[json.loads(s) for s in path.read_text().splitlines() if s]
    initial=path.with_name('initial.json')
    if initial.exists():branch.insert(0,json.loads(initial.read_text()))
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained',sharex=True)
    for row,category in enumerate(('RankHigh','Pair')):
        for col,kind in enumerate(('current','average')):
            ax=axes[row,col]
            ax.plot([r['update']-2580 for r in control],[r[kind][category] for r in control],
                color='#697788',label='Original M, historical production')
            ax.plot([r['added_updates'] for r in branch],[r[kind]['categories'][category] for r in branch],
                color='#bb5928',label='Refitted M, retained regrets/average')
            ax.set_title(f'{kind.title()} strategy — {category}')
            ax.set_ylabel('Opening probability (%)');ax.set_xlabel('CFR+ updates after checkpoint 2580')
            ax.minorticks_on();ax.grid(which='major',alpha=.25);ax.grid(which='minor',alpha=.08)
            ax.legend(fontsize=8)
    fig.suptitle('A free historical control for opening behavior — not a playing-strength comparison')
    fig.savefig(ROOT/'docs/figures/pbs_six_frontier_opening_control_20261201.png',dpi=180)
    common=[r for r in branch if r['update'] in historical]
    latest=common[-1] if common else None
    if latest:
        old=historical[latest['update']]
        print(json.dumps(dict(matched_update=latest['update'],rows=len(control),
            original_high={k:old[k]['RankHigh'] for k in ('current','average')},
            refit_high={k:latest[k]['categories']['RankHigh'] for k in ('current','average')})))
        fig,axes=plt.subplots(2,1,figsize=(12,7),layout='constrained',sharex=True)
        for ax,kind in zip(axes,('current','average')):
            x=list(range(12));a=old['claims'][kind];b=latest[kind]['claim_percent'][:12]
            ax.bar([v-.19 for v in x],a,width=.38,color='#697788',label=f'Original M at update {latest["update"]}')
            ax.bar([v+.19 for v in x],b,width=.38,color='#bb5928',label=f'Refitted M at update {latest["update"]}')
            ax.set_title(kind.title()+' opening strategy');ax.set_ylabel('Unconditional opening probability (%)')
            ax.set_xticks(x,[f'High {i+1}' for i in range(6)]+[f'Pair {i+1}' for i in range(6)])
            ax.grid(axis='y',alpha=.22);ax.legend(fontsize=8)
        axes[-1].set_xlabel('Opening claim; rarer two-pair/trips/full-house/quads omitted')
        fig.suptitle('Which opening ranks changed? Matched update, identical starting checkpoint')
        fig.savefig(ROOT/'docs/figures/pbs_six_frontier_opening_ranks_20261201.png',dpi=180)

if __name__=='__main__':main()
