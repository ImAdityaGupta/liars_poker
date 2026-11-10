import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main(a):
    out=Path(a.out);rows=json.loads((out/'summary.json').read_text())
    final=json.loads((out/'final/summary.json').read_text()) if (out/'final/summary.json').exists() else None
    independent=json.loads((out/'final/independent.json').read_text()) if (out/'final/independent.json').exists() else None
    checks=[]
    for folder in sorted(out.glob('final*')):
        if (folder/'summary.json').exists():
            check=json.loads((folder/'summary.json').read_text())
            check['independent']=json.loads((folder/'independent.json').read_text()) if (folder/'independent.json').exists() else None
            checks.append(check)
    stem='pbs18_block_learning_20261104'
    Path(f'docs/data/{stem}.json').write_text(json.dumps(dict(rounds=rows,final=final,independent=independent,final_checks=checks),indent=2))
    fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
    scored=[r for r in rows if 'evaluation' in r]
    ax.plot([r['round'] for r in scored],[r['evaluation']['gap_percent'] for r in scored],marker='o',color='#247a76',label='Routine evaluation (32 seeds)')
    for i,check in enumerate(checks):
        rnd=int(Path(check['source']).name.removeprefix('round'))
        ax.scatter([rnd],[check['evaluation']['gap_percent']],marker='D',zorder=4,label=f"Final check, round {rnd} ({check['evaluation']['seeds']} seeds)")
    ax.legend()
    ax.set(xlabel='Training round (0 = initialized model)',ylabel='Exact full-BR gap of fixed seed population (%)',title='Depth-two neural block learning')
    ax.set_xticks([r['round'] for r in rows]);ax.grid(alpha=.25)
    fig.savefig(f'docs/figures/{stem}.png',dpi=160);plt.close(fig)
    md=Path('docs/experiments/showdown_rank6/2026-11-04_00-40-00_pbs18_neural_block_learning.md')
    text=md.read_text().split('\n## Results\n')[0]+'\n## Results\n\n'
    text+=f'![Learning curve](../../figures/{stem}.png)\n\n'
    text+='| Round | Seed population | Exact gap | P1 win vs BR | P2 win vs BR | Collection min | Fit min | Evaluation min |\n|---:|---:|---:|---:|---:|---:|---:|---:|\n'
    for r in rows:
        e=r.get('evaluation');fit=r.get('fit',{});fit=fit if isinstance(fit,dict) else {}
        cells=f"{e['seeds']} | {e['gap_percent']:.5f}% | {e['p1_win']:.5f}% | {e['p2_win']:.5f}%" if e else 'not evaluated | — | — | —'
        text+=f"| {r['round']} | {cells} | {r.get('collection',{}).get('seconds',0)/60:.2f} | {fit.get('seconds',0)/60:.2f} | {e['seconds']/60 if e else 0:.2f} |\n"
    for check in checks:
        text+=f"\nFinal check: {check['evaluation']['gap_percent']:.6f}% with {check['evaluation']['seeds']} seeds, source `{check['source']}`.\n"
        if check['independent']:text+=f"\nIndependent CPU/FP64 verification: {check['independent']['gap_percent']:.6f}%.\n"
    text+=f'\n[Raw scores](../../data/{stem}.json). Exact scores describe each finite population; no sampled-game confidence interval applies.\n'
    md.write_text(text)
    print(json.dumps(dict(report=str(md),completed_rounds=len(rows)-1)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);main(p.parse_args())
