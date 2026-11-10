"""Compact completed bootstrap evidence and learning-curve figure."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    root=Path('artifacts/pbs18_20261103/bootstrap_depth4')
    summary=json.loads((root/'summary.json').read_text());fits=[]
    for folder in sorted(root.glob('round*')):
        path=folder/'fit/events.jsonl'
        if path.exists():
            fits.append(dict(round=folder.name,events=[json.loads(line) for line in path.read_text().splitlines()]))
    evidence=dict(summary=summary,fits=fits)
    for name,path in [('retention',root/'retention_check/result.json'),('finished',root/'finished.json'),
                      ('initial_deployment',root/'initial_deployment/summary.json'),
                      ('selected_deployment',root/'selected_deployment/summary.json')]:
        if path.exists():evidence[name]=json.loads(path.read_text())
    path=root/'retention_check/fit/events.jsonl'
    if path.exists():evidence['retention_fits']=[json.loads(line) for line in path.read_text().splitlines()]
    for mode in ('block_average','block_sample'):
        path=root/'selected_deployment'/f'd4_{mode}_256_independent.json'
        if path.exists():evidence[mode+'_independent']=json.loads(path.read_text())
    Path('docs/data/pbs18_bootstrap_20261103.json').write_text(json.dumps(evidence,indent=2))
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    for arm in fits:
        rows=[r for r in arm['events'] if 'exact_gap_percent' in r]
        axs[0].plot([r['update'] for r in rows],[r['exact_gap_percent'] for r in rows],marker='o',label=arm['round'])
        rows=[r for r in arm['events'] if 'training' in r]
        axs[1].plot([r['update'] for r in rows],[r['training']['weighted_rmse'] for r in rows],marker='o',label=arm['round'])
    baseline=summary[0]['incumbent_gap_percent']
    axs[0].axhline(baseline,color='black',ls='--',label=f'Initial policy: {baseline:.4f}%')
    if 'retention_fits' in evidence:
        rows=[r for r in evidence['retention_fits'] if 'exact_gap_percent' in r]
        axs[0].plot([r['update'] for r in rows],[r['exact_gap_percent'] for r in rows],marker='s',ls=':',label='Conservative retention fit')
    axs[0].set(title='Actual policy quality during fitting',xlabel='Fitting updates within round',ylabel='Exact full-BR gap (%)')
    axs[1].set(title='Fit to search-generated training targets',xlabel='Fitting updates within round',ylabel='Weighted training RMSE',yscale='log')
    for ax in axs:ax.grid(which='both',alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('PBS18: frozen-target depth-four bootstrapping',fontsize=14)
    fig.savefig('docs/figures/pbs18_bootstrap_20261103.png',dpi=170);plt.close(fig)
    print(json.dumps({'kind':'report_complete','data':'docs/data/pbs18_bootstrap_20261103.json'}),flush=True)


if __name__=='__main__':main()
