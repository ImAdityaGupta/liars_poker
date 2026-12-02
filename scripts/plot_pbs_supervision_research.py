"""Plots from the small locally mirrored JSON, never from model artifacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

root=Path(__file__).resolve().parents[1]
d=json.loads((root/'docs/data/pbs_context_research_20261126.json').read_text(encoding='utf8'))
fig,axs=plt.subplots(1,3,figsize=(14,4),layout='constrained')
colors=['#246b95','#c15a34','#398252','#8a589b']
labels={'vector':'Vector targets','posterior_matrix':'Matrix: posterior only','mixed_matrix':'Matrix: mixed weighting','conditional_posterior_matrix':'Conditional matrix: posterior'}
for (name,v),color in zip(d.get('supervision_audit',{}).get('arms',{}).items(),colors):
    steps=[r['step'] for r in v['curve']]
    for ax,split in zip(axs[:2],['train','valid']):
        ax.plot(steps,[r['metrics'][split]['weighted_rmse'] for r in v['curve']],'-o',markersize=3,color=color,label=labels[name])
for ax,title in zip(axs[:2],['Training value error','Held-out value error']):
    ax.set_title(title);ax.set_xlabel('Fitting updates');ax.set_ylabel('Posterior RMSE, utility units')
    ax.xaxis.set_major_locator(MultipleLocator(1000));ax.xaxis.set_minor_locator(MultipleLocator(250))
    ax.grid(alpha=.3);ax.grid(which='minor',alpha=.1);ax.set_axisbelow(True)
axs[0].legend(fontsize=7)
g=d.get('grafted_gap',{}).get('summary',{})
names=['original','dense_vector','dense_matrix','global4_matrix']
if g:
    axs[2].bar(range(4),[g[n]['mean_gap'] for n in names],color=colors)
    axs[2].set_xticks(range(4),['Original','Vector\nrefit','Matrix\nrefit','Conditional\nmatrix'])
    axs[2].set_title('12-root local best-response test')
    axs[2].set_ylabel('Mean gap in the common teacher tree')
    axs[2].yaxis.set_minor_locator(MultipleLocator(.005));axs[2].grid(axis='y',alpha=.3);axs[2].set_axisbelow(True)
fig.suptitle('More accurate profile fitting is not automatically a better continuation model',fontsize=13)
fig.text(.5,-.04,'Exploratory held-out histories; the right panel is a local restricted-tree diagnostic, not whole-game exploitability.',ha='center',fontsize=9)
for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_supervision_audit_20261126.{ext}',dpi=170,bbox_inches='tight')

if d.get('density_fit'):
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    allfits={**d['density_fit'],**d.get('multiaction_fit',{}).get('arms',{}),**d.get('routing_fit',{})}
    selected=['dense_512','game_512','actor2_opponent2','actor4_opponent4','routed_residual']
    for name,color in zip(selected,colors+['#bc8b24']):
        if name not in allfits:continue
        v=allfits[name]
        steps=[r['step'] for r in v['curves']]
        for ax,split in zip(axs,['train','valid']):
            ax.plot(steps,[r['metrics'][split]['weighted_rmse'] for r in v['curves']],'-o',color=color,markersize=3,label=name)
    for ax,title in zip(axs,['Training','Fresh belief samples from the same range bank']):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Fitting updates');ax.set_ylabel('Posterior value RMSE')
        ax.xaxis.set_major_locator(MultipleLocator(2000));ax.minorticks_on();ax.grid(alpha=.3);ax.grid(which='minor',alpha=.1)
    axs[0].legend(fontsize=8);fig.suptitle('Concentrated supervision at one latest claim')
    for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_density_20261126.{ext}',dpi=170,bbox_inches='tight')

if d.get('small_game_extended'):
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for (name,v),color in zip({**d['small_game_extended'],**d.get('small_game_actor_only',{})}.items(),['#398252','#8a589b','#bc8b24']):
        for ax,key in zip(axs,['valid','fresh_real']):
            ax.plot([r['step'] for r in v['curves']],[r['metrics'][key]['weighted_rmse'] for r in v['curves']],'-o',color=color,label=name,markersize=4)
    for ax,title in zip(axs,['Same-family validation (selection set)','Fresh real beliefs (diagnostic only)']):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Fitting updates');ax.set_ylabel('Posterior value RMSE')
        ax.xaxis.set_major_locator(MultipleLocator(8000));ax.xaxis.set_minor_locator(MultipleLocator(2000));ax.grid(alpha=.3);ax.grid(which='minor',alpha=.1)
    axs[0].legend(fontsize=9);fig.suptitle('More fitting, unchanged labels and learning rate')
    for ext in ('png','svg'):fig.savefig(root/f'docs/figures/pbs_small_game_extended_20261126.{ext}',dpi=170,bbox_inches='tight')
