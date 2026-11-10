"""Refresh completed 4v4 results and figures from the archived precision evidence."""
import json,re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MultipleLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/showdown_rank6_precision_final_20261028.json').read_text(encoding='utf-8-sig'))
paired=json.loads((ROOT/'docs/data/rho_paired_late_comparisons_20261028.json').read_text())
assert data['precision']['status']['status']==data['p1_precision']['status']['status']=='complete'
p1={m['tag']:m for m in data['p1_precision']['metrics']}
opt={m['job']['tag']:m for m in data['precision']['metrics'] if m['job']['mode']=='optimized'}
ext=sorted((m for m in data['precision']['metrics'] if m['job']['tag'].startswith('rho07_ext_')),key=lambda m:m['job']['tag'])
def fmt(m,seat):
    v=m[f'p{seat}_win'];lo,hi=m[f'p{seat}_win_ci95']
    return f'{100*v:.4f}% [{100*lo:.4f}, {100*hi:.4f}]'
mu=p1['Mu11+S1'];rho=opt['rho07']
gap=1-mu['p1_win']-rho['p2_win']
half=(np.diff(mu['p1_win_ci95'])[0]+np.diff(rho['p2_win_ci95'])[0])/2
gap_info=dict(p1_policy='Mu11+S1',p2_policy='original rho07+S2 (2000 updates)',gap=gap,
              ci95_conservative=[gap-half,gap+half],method='Sum of marginal standard errors; allows unknown covariance.')
(ROOT/'docs/data/showdown_rank6_gap_20261028.json').write_text(json.dumps(gap_info,indent=2)+'\n')

plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
for ax in axes:
    ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
x=np.arange(1,8);y=np.array([opt[f'rho{i:02d}']['p2_win'] for i in x])
ci=np.array([opt[f'rho{i:02d}']['p2_win_ci95'] for i in x]).T
axes[0].errorbar(x,y,yerr=np.abs(ci-y),color='#167c80',marker='o',capsize=4,lw=1.8,label='rho + S2')
r=opt['R06'];axes[0].axhline(r['p2_win'],color='#bc8530',ls='--',label='R06 + B')
axes[0].axhspan(*r['p2_win_ci95'],color='#bc8530',alpha=.12)
axes[0].set(title='Across meta iterations',xlabel='Original rho meta iteration',ylabel='P2 wins vs optimized early + own D1')
axes[0].set_xticks(x);axes[0].legend(frameon=False,loc='lower right')
x=np.array([int(m['job']['tag'].split('_')[-1]) for m in ext]);y=np.array([m['p2_win'] for m in ext])
ci=np.array([m['p2_win_ci95'] for m in ext]).T
axes[1].errorbar(x,y,yerr=np.abs(ci-y),color='#6552ac',marker='o',capsize=4,lw=1.8)
axes[1].axvline(2000,color='#888',ls=':',lw=1)
axes[1].text(2100,min(y)+.0005,'4× deals/update\nafter 2,000',color='#666',fontsize=9)
axes[1].set(title='Within the reconstructed rho07 solve',xlabel='CFR+ update (fixed menu)',ylabel='P2 wins vs direct own D1')
axes[1].xaxis.set_major_locator(MultipleLocator(1000))
fig.suptitle('69 claims: meta-iteration plateau versus further CFR+ improvement',fontsize=13)
folder=ROOT/'docs/figures';folder.mkdir(exist_ok=True)
fig.savefig(folder/'showdown_rank6_rho_precision_20261028.png',dpi=180)
plt.close(fig)

path=ROOT/'docs/explainers/showdown_rank6_progress.md';text=path.read_text(encoding='utf-8')
row=f'| 4 | 4 | Rho meta loop stopped; precision scores complete | **Mu11+S1: {fmt(mu,1)}** | **Rho07+S2: {fmt(rho,2)}** | **{100*gap:.3f}% [{100*(gap-half):.3f}%, {100*(gap+half):.3f}%]** |'
text=re.sub(r'^\| 4 \| 4 \|.*$',lambda _:row,text,flags=re.M)
explanation=(f'The 4v4 gap is **{100*gap:.4f} percentage points [{100*(gap-half):.4f}, {100*(gap+half):.4f}]**, '
    'for Mu11+S1 and **original rho07+S2 at 2,000 updates**, each measured with\n'
    '4,194,304 games against its own saved optimized-start attacker. The gap CI\n'
    'conservatively uses `SE(P1) + SE(P2)` to allow unknown covariance.\n'
    '[Calculation](../data/showdown_rank6_gap_20261028.json). The extended 5,000-update\n'
    'policy has only a direct-D1 score so far and is not substituted into this gap.\n\n')
text=re.sub(r'The 4v4 gap is .*?(?=## 4v4 evidence)',lambda _:explanation,text,flags=re.S)
section=['## 4v4 evidence (69 claims)','',
    '**All 27 rho/reference evaluations and both P1 precision replays are complete.**',
    'The rho meta loop is stopped by user decision: no additional menu expansion.',
    'The remaining strong diagnostic is optimized early play + own frozen D1 for',
    'the extended rho07 policy. A longer fixed-menu solve is under discussion, not running.','',
    '| Policy | Target seat | Attacker | Win rate [95% sampling CI] |',
    '| --- | --- | --- | --- |']
for tag,m in p1.items():section.append(f'| {tag} | P1 | Optimized first P2 decision + own frozen D1 | **{fmt(m,1)}** |')
for tag,m in opt.items():section.append(f'| {tag}+'+('B' if tag=='R06' else 'S2')+f' | P2 | Optimized first two P1 decisions + own frozen D1 | **{fmt(m,2)}** |')
section += [f'| Extended rho07, 5,000 | P2 | **Direct own D1 only** | **{fmt(ext[-1],2)}** |','',
    'All rows above use 4,194,304 games. Original rho policies use their 2,000-update snapshots.',
    'Mu11 beats M10 against their respective saved attackers by **+0.2842 percentage',
    'points [0.2598, 0.3087]** on matched streams. Rho07 minus rho06 is **−0.0019',
    'points [−0.0224, +0.0186]**: no measurable meta-iteration gain.','',
    '![Rho meta-iteration and fixed-menu CFR+ precision curves](../figures/showdown_rank6_rho_precision_20261028.png)','',
    'Error bars are 95% sampling CIs. **The panels use different attackers** and',
    'their heights must not be directly compared. The right panel is a reconstructed',
    'run: its 2,000-update policy did not exactly reproduce original rho07.','',
    '| Extended rho07 updates | P2 wins vs direct D1 [95% CI] | Games |',
    '| ---: | --- | ---: |']
for m in ext:section.append(f"| {int(m['job']['tag'].split('_')[-1]):,} | {fmt(m,2)} | {m['games']:,} |")
section += ['',
    'On the shared first 1,048,576 games, 5,000 vs 4,000 updates improves by',
    '**+0.0415 points [0.0210, 0.0621]**; vs 4,500 by **+0.0199 [0.0033, 0.0365]**.',
    'These paired differences use the same-sized subset, so they differ slightly',
    'from subtracting the full-sample means in the table. Gains persist but diminish.',
    'At the measured ~5 seconds/update, another 1,000 updates costs ~85 minutes',
    'of solving plus loading/evaluation. No further solve has been launched.','',
    '[Precision evidence](../data/showdown_rank6_precision_final_20261028.json),',
    '[paired comparisons](../data/rho_paired_late_comparisons_20261028.json),',
    '[implementation and validation report](../experiments/69_claim/2026-10-28_20-56-38_69_claim_rho_tensor_precision.md).',
    'These are restricted-attacker scores, not exact exploitability. CIs cover',
    'sampling noise only, not missed exploits or continuation-estimation error.','',]
text=re.sub(r'## 4v4 evidence.*?(?=Sources:)',lambda _:'\n'.join(section)+'\n',text,flags=re.S)
text=re.sub(r'Now running the 2v2 snapshot/evaluation schedule.*?Dashboard: http://localhost:18804\.',
    '2v2 is paused; the asymmetric/3v3 rotating queue continues on VM58022207. Dashboard: http://localhost:18804.',text,flags=re.S)
path.write_text(text,encoding='utf-8')
print(f'Updated 4v4 gap: {100*gap:.4f}% [{100*(gap-half):.4f}, {100*(gap+half):.4f}]')
