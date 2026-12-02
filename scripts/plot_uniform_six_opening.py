"""Explain saved opening changes without conflating them with strength gains."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/pbs_uniform_six_opening_20261129.json').read_text())
history=[json.loads(x) for x in (ROOT/'artifacts/pbs_uniform_six_20261129/pipeline_results/production_training_432.jsonl').read_text().splitlines()]
history=[r for r in history if r['stage']=='final_cfr']
old=json.loads((ROOT/'docs/data/pbs_opening_rules_20261125.json').read_text())['analysis']
fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
colors={'G50':'#718096','2x2_50':'#ca762b','Uniform6 average':'#126b99'}
ax=axes[0,0]
names=list(colors);bottom=np.zeros(len(names))
for title,key,color in [('High cards1–5','lower_high_percent','#afc9e8'),('Six high','six_high_percent','#437ab1'),('Any pair','pair_percent','#e5a45b')]:
    vals=[data['policies'][name][key] for name in names]
    ax.bar(names,vals,bottom=bottom,label=title,color=color)
    for i,v in enumerate(vals):
        if v>4:ax.text(i,bottom[i]+v/2,f'{v:.1f}%',ha='center',va='center',fontsize=10)
    bottom+=vals
ax.bar(names,100-bottom,bottom=bottom,color='#8a74a5',label='Other claims')
ax.set_title('The main shift is away from six high',fontweight='bold')
ax.set_ylabel('Opening probability (%)');ax.set_ylim(0,100)
ax.set_xticks(range(len(names)),['G50\n4,096 updates','2x2_50\n8,192 updates','Uniform six\n176 final-tree updates'])
ax.legend(fontsize=9,loc='upper left',bbox_to_anchor=(0,-.14),ncol=2,frameon=False)
ax=axes[0,1];x=np.arange(12);width=.25
for i,(name,color) in enumerate(colors.items()):
    ax.bar(x+(i-1)*width,data['policies'][name]['claim_percent'][:12],width=width,label=name,color=color)
ax.set_xticks(x,[f'{r} high' for r in range(1,7)]+[str(r)*2 for r in range(1,7)],rotation=50)
ax.set_ylabel('Opening probability (%)');ax.set_title('High pairs remain the dominant openings',fontweight='bold')
ax=axes[1,0];x=[r['phase_update'] for r in history]
for name,col,key in [('Any high card','#437ab1','RankHigh'),('Any pair','#ca762b','Pair')]:
    ax.plot(x,[r['average']['categories'][key] for r in history],label=name+' — average',color=col,lw=2)
    ax.plot(x,[r['current']['categories'][key] for r in history],color=col,lw=.6,alpha=.25)
ax.plot(x,[r['average']['claim_percent'][5] for r in history],label='Six high — average',color='#4c9671',lw=2)
ax.set_xlabel('CFR+ updates since final tree growth (averaging restarted)')
ax.set_ylabel('Opening probability (%)');ax.set_title('Still early; faint curves are individual iterates',fontweight='bold')
ax.legend(frameon=False,fontsize=9);ax.set_ylim(0,100)
ax=axes[1,1];support=[0,1,2,3,4];width=.25
for i,(name,color) in enumerate(colors.items()):
    ax.bar(np.arange(5)+(i-1)*width,[data['policies'][name]['pair_claim_support'][str(n)] for n in support],width=width,color=color,label=name)
ax.set_xticks(range(5),['0','1','2','3','4'])
ax.set_xlabel('Copies of the claimed rank in P1’s own five cards')
ax.set_ylabel('Share of pair openings (%)')
ax.set_title('Pair bluffs and supported pairs remain similar',fontweight='bold')
for ax in axes.flat:
    ax.set_axisbelow(True);ax.grid(axis='y',which='major',alpha=.2);ax.grid(axis='y',which='minor',alpha=.08)
    ax.yaxis.set_minor_locator(MultipleLocator(5));ax.spines[['top','right']].set_visible(False)
fig.suptitle('Uniform-six opening at saved update432: behaviour, not a strength result',fontsize=16,fontweight='bold')
fig.supxlabel('Exact physical-deal weighting across246 rank-count hands. No sampled games; no confidence intervals required. Different training budgets.',fontsize=10)
for extension in ('png','svg'):
    path=ROOT/f'docs/figures/pbs_uniform_six_opening_20261129.{extension}';fig.savefig(path,dpi=170)
print(json.dumps({name:{k:v for k,v in row.items() if k in ('high_card_percent','pair_percent','lower_high_percent','six_high_percent','entropy_bits')} for name,row in data['policies'].items()},indent=2))
