"""Plot the available historical opening curves, without implying new traces."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MultipleLocator
ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/pbs_saved_opening_curves_20261124.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,4.8),layout='constrained')
for ax,key,title in zip(axs,['high_card','pair','six_high'],['Any high-card opening','Any pair opening','Six high alone']):
    for name,label,color in [('projected4k','Earlier 4k','#8c9db0'),('projected64k','Earlier 64k','#ba6710'),('projected256k','Earlier 256k (C1 recipe)','#2467ad')]:
        r=data[name];ax.plot([x['updates'] for x in r],[x[key] for x in r],'-o',label=label,color=color)
    ax.set_xscale('log',base=2);ax.set_xticks([128,256,1024,4096]);ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_ylim(0,100);ax.yaxis.set_major_locator(MultipleLocator(20));ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax.set_title(title,fontweight='bold');ax.set_xlabel('CFR+ updates on the final fixed tree')
    ax.set_ylabel('Exact opening probability (%)');ax.grid(which='major',alpha=.2);ax.grid(which='minor',alpha=.08)
    for s in ['top','right']:ax.spines[s].set_visible(False)
axs[0].legend(frameon=False)
fig.suptitle('Saved historical CFR+ opening averages — not new C2/C4/C5 traces',fontweight='bold',fontsize=16)
fig.supxlabel('Exact deal-weighted running averages. No new games or solves. The five current candidates retained final opening policies only.',fontsize=10)
out=ROOT/'docs/figures/pbs_saved_opening_curves_20261124.png';fig.savefig(out,dpi=180);print(out)
