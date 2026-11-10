"""Compact report for the depth-two opening / matched terminal oracle test."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    base=Path('artifacts/pbs18_20261103/depth2_matched_oracle')
    rows=json.loads((base/'scores.json').read_text())
    check=json.loads((base/'independent_0256.json').read_text())
    assert abs(check['gap_percent']-rows[-1]['gap_percent'])<.001
    data=Path('docs/data/pbs18_depth2_matched_oracle_20261103.json')
    data.write_text(json.dumps(dict(scores=rows,independent=check),indent=2))
    fig,axes=plt.subplots(1,2,figsize=(11,4.3),layout='constrained')
    axes[0].plot([r['iteration'] for r in rows],[r['gap_percent'] for r in rows],marker='o',color='#277b88')
    axes[0].set(xlabel='Opening CFR+ updates',ylabel='Exact full-BR gap (%)',xscale='log',yscale='log',title='Depth-two opening with matched oracle tails')
    axes[1].plot([r['seconds']/60 for r in rows],[r['gap_percent'] for r in rows],marker='o',color='#277b88')
    axes[1].set(xlabel='Elapsed minutes',ylabel='Exact full-BR gap (%)',yscale='log',title='Compute cost')
    for ax in axes:ax.grid(which='major',alpha=.35);ax.grid(which='minor',alpha=.12)
    figure=Path('docs/figures/pbs18_depth2_matched_oracle_20261103.png')
    fig.savefig(figure,dpi=170);plt.close(fig)
    report=Path('docs/experiments/showdown_rank6/2026-11-03_23-20-00_pbs18_depth2_matched_oracle.md')
    text=report.read_text().split('\n## Results\n')[0]
    text+='\n## Results\n\nCompleted. Final score independently verified with CPU/FP64 full best responses.\n\n'
    text+='![Depth-two oracle convergence](../../figures/pbs18_depth2_matched_oracle_20261103.png)\n\n'
    text+='| Opening updates | Exact gap | P1 wins vs BR | P2 wins vs BR | Elapsed minutes | Largest accepted leaf gap |\n|---:|---:|---:|---:|---:|---:|\n'
    for r in rows:
        text+=f"| {r['iteration']} | {r['gap_percent']:.6f}% | {r['p1_win']:.6f}% | {r['p2_win']:.6f}% | {r['seconds']/60:.2f} | {r['accepted_leaf_gap_max']:.6f}% |\n"
    text+='\n[Raw scores](../../data/pbs18_depth2_matched_oracle_20261103.json). These are exact full-game scores of saved policies, so there is no sampled-game CI.\n'
    report.write_text(text)
    print(json.dumps(dict(report=str(report),data=str(data),final=rows[-1])),flush=True)


if __name__=='__main__':main()
