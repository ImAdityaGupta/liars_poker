"""Publish the fixed November 24 analysis; no remote compute or policy edits."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'docs/data/pbs_five_search_20261124.json').read_text())
tags=list(data['openings'])
colors=['#8d9eae','#247ba0','#58a781','#eab64e','#be638d','#7d63a6']
short=['C1: 256k','C2: full 4 ply','C3: later 64k','C4: full 4 + 1M','C5: 16 growth stages']
out=ROOT/'docs/figures/pbs_five_search_20261124.png'
fig,axes=plt.subplots(2,2,figsize=(15,10),layout='constrained')
fig.suptitle('Frozen continuation, different search trees',fontsize=21,fontweight='bold')
ax=axes[0,0];left=np.zeros(5)
for i,(name,color) in enumerate(zip(data['category_names'],colors)):
    v=np.array([data['openings'][tag]['categories'][i] for tag in tags])
    ax.barh(short,v,left=left,color=color,label=name)
    for j,x in enumerate(v):
        if x>4:ax.text(left[j]+x/2,j,f'{x:.1f}%',ha='center',va='center',color='white',fontweight='bold')
    left+=v
ax.invert_yaxis();ax.set_xlim(0,100);ax.set_xlabel('Exact opening probability (%)')
ax.set_title('P1 opening categories — no sampling error',loc='left',fontweight='bold')
ax.xaxis.set_major_locator(MultipleLocator(20));ax.xaxis.set_minor_locator(MultipleLocator(5))
ax.legend(ncol=3,fontsize=8,loc='lower left',bbox_to_anchor=(0,1.04),frameon=False)
ax=axes[0,1];x=np.arange(12);palette=['#2467ad','#087e79','#ba6710','#9851a4','#bf4453']
for j,tag in enumerate(['C1','C2','C4','C5']):
    ax.bar(x+(j-1.5)*.20,data['openings'][tag]['claims'][:12],.20,label=tag,color=palette[tags.index(tag)])
labels=data['claim_labels'][:12];ax.set_xticks(x,labels,rotation=45,ha='right')
ax.set_ylabel('Exact opening probability (%)');ax.set_title('Which high card or pair?',loc='left',fontweight='bold')
ax.legend(frameon=False);ax.text(.02,.96,'C3 is identical to C1',transform=ax.transAxes,va='top',fontsize=9)
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax=axes[1,0]
for i,tag in enumerate(tags):
    row=data['common'][tag];lo,hi=row['gap_ci']
    ax.errorbar(row['gap'],i,xerr=[[row['gap']-lo],[hi-row['gap']]],fmt='o',color=palette[i],capsize=4)
    ax.text(4.7,i,f"{row['gap']:.2f} pp",va='center',fontsize=10)
ax.set_yticks(range(5),short);ax.invert_yaxis();ax.axvline(0,color='#555',ls='--',lw=1)
ax.set_xlim(-2,6.1);ax.set_xlabel('Own-D1 gap (percentage points); lower is better')
ax.set_title(f"Same first {data['common_n']} public trajectories per seat · 95% CIs",loc='left',fontweight='bold',fontsize=11)
ax.xaxis.set_major_locator(MultipleLocator(1));ax.xaxis.set_minor_locator(MultipleLocator(.5))
ax=axes[1,1]
series=[('Earlier 4k',data['history']['projected4k']['categories'][0]),('Earlier 64k',data['history']['projected64k']['categories'][0]),('256k / C1',data['openings']['C1']['categories'][0]),('Full 4 / C2',data['openings']['C2']['categories'][0]),('Full 4 + 1M / C4',data['openings']['C4']['categories'][0])]
ax.bar(range(5),[v for _,v in series],color=['#abb6c0','#abb6c0',palette[0],palette[1],palette[3]])
for i,(_,v) in enumerate(series):ax.text(i,v+2,f'{v:.1f}%',ha='center')
ax.set_xticks(range(5),[name for name,_ in series],rotation=25,ha='right');ax.set_ylim(0,105)
ax.set_ylabel('High-card opening probability (%)');ax.set_title('No monotonic convergence in high-card share',loc='left',fontweight='bold',fontsize=11)
ax.yaxis.set_major_locator(MultipleLocator(20));ax.yaxis.set_minor_locator(MultipleLocator(5))
for ax in axes.flat:
    ax.set_axisbelow(True);ax.grid(which='major',alpha=.2);ax.grid(which='minor',alpha=.07)
    for sp in ('top','right'):ax.spines[sp].set_visible(False)
fig.supxlabel('5v5, six ranks. Exact opening averages weighted by physical deal probabilities.\nD1 is a restricted attacker; intervals cover sampling error, not unmeasured exploitability. Search trees differ, so the last panel is not a controlled convergence curve.',fontsize=10)
fig.savefig(out,dpi=170);plt.close(fig)

def ci(s):return f"{s['mean']:.3f}% [{s['ci'][0]:.3f}, {s['ci'][1]:.3f}]"
lines=['## First results and exact opening behaviour — 24 November 11:05 UTC','',
'The queue remains running. This read-only analysis used cached opening strategies and completed score records; it did not run new games or pause evaluation. The strongest descriptive pattern is the low own-D1 gaps of C2 and C4. **The paired comparisons still include zero**, so their advantage and the value of C4\'s additional million edges are not yet settled.','',
'![Opening choices, claim probabilities, matched scores, and earlier edge budgets](../../figures/pbs_five_search_20261124.png)','',
'### Scores on equal-sized samples','',
f'For an equal-sample comparison, every row below uses the same first **{data["common_n"]} public trajectories per seat**. All compatible hand pairs are integrated within each trajectory. These are scores against each policy\'s own D1, not head-to-head matches. Brackets are nominal 95% CIs.','',
'| Candidate | P1 win against own D1 | P2 win against own D1 | D1 gap (pp) |','|---|---:|---:|---:|']
for tag in tags:
    r=data['common'][tag];lines.append(f"| {tag} | {ci(r['P1'])} | {ci(r['P2'])} | {r['gap']:.3f} [{r['gap_ci'][0]:.3f}, {r['gap_ci'][1]:.3f}] |")
lines+=['','Gap is `100 - P1 win% - P2 win%`. A negative estimate does not demonstrate equilibrium or negative exploitability: D1 is restricted and these scores have sampling uncertainty. The displayed CIs do not bound the gap to an exact best response.','',
'### Paired differences','',
'We pair each seat and trajectory index using the shared random seeds, and estimate uncertainty from the per-trajectory differences. Actions can diverge between candidates, so shared seeds only partly reduce variance. Positive values below mean a smaller D1 gap. These are exploratory, pointwise intervals across several comparisons.','',
'| Change | Estimated gap reduction (pp) | 95% CI |','|---|---:|---:|']
for key,r in data['pairs'].items():lines.append(f"| {key} | {r['gap_reduction']:+.3f} | [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] |")
lines+=['',
'- **C2 versus C1:** broader opening coverage is the leading useful change, with an estimated 1.73 pp reduction. More precision is needed; its paired interval crosses zero.',
'- **C4 versus C2:** no clear extra strength yet from another million edges. Both currently look promising; C4 is not established as better.',
'- **C3 versus C1:** sixteen times the later expansion budget has not produced a clear gain. It took 49.5 versus 22.6 minutes to score the matched 128/seat batch, excluding the shared opening. More late compute alone is not yet paying off.',
'- **C5 versus C1:** more frequent growth is not an established improvement. It changes the selected tree substantially, but the current scores do not favor it.',
'- **Commitment:** C1 is not clearly better than the historical re-solving 256k policy (1.884 pp [1.012, 2.756], 512/seat). The old and new sample sets differ, so this is not a paired estimate.','',
'### Exact opening probabilities','',
'These are **P1\'s first-move probabilities**, integrating all 246 rank-count hands with `product(comb(4, count)) / comb(24, 5)`. They use the saved realization-weighted average policy, not the last CFR iterate and not sampled games. No sampling CIs are needed. C1 and C3 were verified identical, element by element.','',
'| Candidate | High card | Pair | Two pair | Trips | Full house | Quads |','|---|---:|---:|---:|---:|---:|---:|']
for tag in tags:lines.append('| '+tag+' | '+' | '.join(f'{v:.4f}%' for v in data['openings'][tag]['categories'])+' |')
lines+=['',
f"**The category percentages conceal large changes within categories.** C1 and C5 have almost identical high-card shares, but C5 opens `4 high` 25.78% of the time versus 6.36% for C1. C2 opens `6 high` 40.70% versus C1's 27.28%. C4 shifts another 17.86 pp from pairs into high cards relative to C2, including **13.00% `1 high`** (C2: {data['openings']['C2']['claims'][0]:.2f}%).",'',
'| Candidate | Six high | Pair of sixes | Conditional action entropy (bits) |','|---|---:|---:|---:|']
for tag in tags:
    r=data['openings'][tag];lines.append(f"| {tag} | {r['claims'][5]:.3f}% | {r['claims'][11]:.3f}% | {r['entropy_bits']:.3f} |")
lines+=['',
'Entropy is averaged over private hands. Lower entropy here means more concentrated decisions; it does not establish a better or more converged policy.',
'', 'Deal-weighted total variation between opening action distributions, computed separately for each hand:','',
'| Comparison | Action probability mass moved |','|---|---:|']
for a,b in [('C1','C3'),('C1','C2'),('C2','C4'),('C1','C5')]:lines.append(f"| {a} vs {b} | {data['tv'][a][b]:.2f}% |")
lines+=['',
'### Are the openings converging with more edges?','',
'**Not demonstrably.** Earlier projected-M openings used high cards 0.31% at 4k added edges, 89.45% at 64k, and 53.06% at 256k. The full-four-ply opening uses 51.29%, but adding another million edges moves it to 69.16%. C2 and C4 still differ by 27.98% in hand-conditional action mass. All five final opening averages use 4,096 updates; these differences come from different trees and growth schedules, not simply extra updates to the same game.',
'',
'Our earlier impression that fewer high-card openings necessarily signalled progress is not supported here. A plausible explanation is that deeper trees change the value of staying in a lower claim versus jumping directly to a pair. That is a hypothesis, not a causal conclusion from this comparison. Equilibrium policies can also differ in behaviour, so opening instability alone does not prove distance from equilibrium.',
'',
'### Latest scores at the analysis snapshot','',
'The live queue is topping up candidates in sequence; unequal sample counts explain small differences from the matched table above. This snapshot is read across files while the queue runs, so adjacent seats may differ by one completed record.','',
'| Candidate | N P1 / P2 | P1 win | P2 win | D1 gap (pp), 95% CI |','|---|---:|---:|---:|---:|']
for tag in tags:
    r=data['scores'][tag];lines.append(f"| {tag} | {r['P1']['n']} / {r['P2']['n']} | {ci(r['P1'])} | {ci(r['P2'])} | {r['gap']:.3f} [{r['gap_ci'][0]:.3f}, {r['gap_ci'][1]:.3f}] |")
lines+=['',
'Next useful evidence is more of the already-running evaluation, particularly C2 versus C4 and C1 versus C2. There is no reason to rebuild openings or begin another large training run to obtain this. Lower D1 gaps here do not by themselves establish superiority to hybrid under a stronger attacker.',
'',
'Reproducibility: `scripts/analyze_pbs_five_search.py` reads only CPU metadata, the small compressed prefix containing root policies, historical saved summaries, and completed score records. `scripts/report_pbs_five_search.py` generates this report and figure. Compact data: [analysis JSON](../../data/pbs_five_search_20261124.json). Full per-hand opening rows remain cached on the VM; neither solver nor scorer code changed.','']
md=ROOT/'docs/experiments/showdown_rank6/2026-11-24_03-35-00_five_frozen_matrix_search_candidates.md'
text=md.read_text(encoding='utf-8');marker='## First results and exact opening behaviour'
text=text.split(marker)[0].rstrip()+'\n\n'+'\n'.join(lines)
# Put findings near the top, before the implementation history.
heading='# Five frozen-M search candidates\n'
if '[Latest results and opening behaviour]' not in text:
    text=text.replace(heading,heading+'\n[Latest results and opening behaviour](#first-results-and-exact-opening-behaviour--24-november-1105-utc).\n',1)
md.write_text(text,encoding='utf-8')
print(out);print(md)

# Exact frozen policy descriptors can be embedded in the page. The live score
# endpoint remains unchanged, and no dashboard or evaluation restart is needed.
panel=dict(category_names=data['category_names'],rows=[dict(tag=tag,
    categories=data['openings'][tag]['categories'],
    six=data['openings'][tag]['claims'][5],entropy=data['openings'][tag]['entropy_bits']) for tag in tags])
page=ROOT/'scripts/pbs_sog_matrix_dashboard.html'
html=page.read_text(encoding='utf-8')
begin='<!-- FIVE_OPENING_ANALYSIS_START -->';end='<!-- FIVE_OPENING_ANALYSIS_END -->'
if begin in html:html=html[:html.index(begin)]+html[html.index(end)+len(end):]
js='''
<!-- FIVE_OPENING_ANALYSIS_START -->
<script>
const fiveOpeningData=__DATA__;
const fiveOpeningPanel=document.createElement('div');
fiveOpeningPanel.innerHTML=`<h3>How P1 opens: exact saved policy probabilities</h3><p class="small muted">All 246 hands are weighted by their physical deal probabilities. These are frozen strategy probabilities, not sampled-game frequencies; no confidence intervals are needed. C1 and C3 have exactly the same opening.</p><div id="five-opening-chart" style="height:350px"></div><div class="table-wrap"><table><thead><tr><th>Candidate</th><th>High card</th><th>Pair</th><th>Other claims</th><th>Six high alone</th><th>Entropy given hand (bits)</th></tr></thead><tbody id="five-opening-table"></tbody></table></div><p class="small muted">More edges do not give a monotonic shift toward pairs: C2 opens high card 51.29%; C4 uses 69.16%. Similar category totals can hide different ranks: C5 opens four high 25.78%, versus C1's 6.36%.</p>`;
fiveSection.append(fiveOpeningPanel);
const renderBeforeOpening=render;let openingDrawn=false;
render=function(d){renderBeforeOpening(d);if(!d.five||openingDrawn)return;openingDrawn=true;
const r=fiveOpeningData.rows;
$('five-opening-table').innerHTML=r.map(x=>'<tr><td>'+x.tag+'</td><td>'+fmt(x.categories[0],2)+'%</td><td>'+fmt(x.categories[1],2)+'%</td><td>'+fmt(x.categories.slice(2).reduce((a,b)=>a+b,0),3)+'%</td><td>'+fmt(x.six,2)+'%</td><td>'+fmt(x.entropy,3)+'</td></tr>').join('');
const c=['#8d9eae','#247ba0','#58a781','#eab64e','#be638d','#7d63a6'];
let l=layout('Candidate');l.barmode='stack';l.xaxis={title:{text:'P1 opening probability (%) — exact deal weighting'},range:[0,100],dtick:10,showgrid:true};l.yaxis={autorange:'reversed'};l.margin={l:50,r:20,t:65,b:60};l.legend={orientation:'h',y:1.18};l.uirevision='frozen-opening';
Plotly.newPlot('five-opening-chart',fiveOpeningData.category_names.map((name,i)=>({type:'bar',orientation:'h',name,y:r.map(x=>x.tag),x:r.map(x=>x.categories[i]),marker:{color:c[i]},hovertemplate:'%{y}: %{x:.3f}%<extra>'+name+'</extra>'})),l,{...config,scrollZoom:true});};
</script>
<!-- FIVE_OPENING_ANALYSIS_END -->
'''.replace('__DATA__',json.dumps(panel,separators=(',',':')))
assert '</body>' in html
html=html.replace('</body>',js+'</body>')
page.write_text(html,encoding='utf-8')
