"""Report the controlled opening comparison without mixing deployment contracts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    base=Path('artifacts/pbs18_20261104')
    oracle=json.loads(Path('artifacts/pbs18_20261103/depth2_matched_oracle/scores.json').read_text())
    net=json.loads((base/'network_opening_oracle_tail/scores.json').read_text())
    probe=json.loads((base/'oracle_network_probe/summary.json').read_text())
    verified=json.loads((base/'network_opening_oracle_tail/independent_0256.json').read_text()) if (base/'network_opening_oracle_tail/independent_0256.json').exists() else None
    stem='pbs18_oracle_network_20261104'
    Path(f'docs/data/{stem}.json').write_text(json.dumps(dict(oracle=oracle,network=net,probe=probe,independent=verified),indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    for rows,label,color in ((oracle,'Oracle leaf values','#247a76'),(net,'Round16 network leaf values','#b85b24')):
        ax.plot([r['iteration'] for r in rows],[r['gap_percent'] for r in rows],marker='o',label=label,color=color)
    ax.set(xscale='log',yscale='log',xlabel='Opening CFR+ updates',ylabel='Exact full-BR gap (%)',title='Same accurate terminal deployment; different opening leaf values')
    ax.grid(which='major',alpha=.35);ax.grid(which='minor',alpha=.12);ax.legend()
    fig.savefig(f'docs/figures/{stem}.png',dpi=160);plt.close(fig)
    md=Path('docs/experiments/showdown_rank6/2026-11-04_03-10-00_pbs18_oracle_network_comparison.md')
    text=md.read_text().split('\n## Results\n')[0]+'\n## Results\n\n'
    text+=f'![Controlled comparison](../../figures/{stem}.png)\n\n'
    text+='Both arms average complete opening-plus-terminal strategies over all opening iterates; no finite-seed mixture is used here.\n\n'
    text+='| Opening updates | Oracle leaf gap | Network leaf gap | Network-arm elapsed min |\n|---:|---:|---:|---:|\n'
    lookup={r['iteration']:r for r in oracle}
    for r in net:
        text+=f"| {r['iteration']} | {lookup[r['iteration']]['gap_percent']:.6f}% | {r['gap_percent']:.6f}% | {r['seconds']/60:.2f} |\n"
    if verified:text+=f"\nFinal network arm independently verified: gap **{verified['gap_percent']:.6f}%**, P1 win {verified['p1_win']:.6f}%, P2 win {verified['p2_win']:.6f}%.\n"
    text+='\n### Prediction error on the saved oracle-query dataset\n\n'
    text+='| Network round | PBS rows | Posterior-weighted RMSE | All-hand RMSE | Maximum absolute error |\n|---:|---:|---:|---:|---:|\n'
    for r in probe['saved_oracle_distribution']:
        text+=f"| {r['round']} | {r['rows']} | {r['weighted_rmse']:.5f} | {r['all_hand_rmse']:.5f} | {r['max_abs']:.5f} |\n"
    text+='\nErrors use signed utility units, not percentage exploitability. Maximum errors can be on zero- or low-probability hands; this table does not assign their causal importance.\n'
    text+=f'\n[Raw data, including fresh round16-query errors](../../data/{stem}.json).\n'
    md.write_text(text);print(json.dumps(dict(report=str(md))),flush=True)


if __name__=='__main__':main()
