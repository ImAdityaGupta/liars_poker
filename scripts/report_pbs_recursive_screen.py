"""Small local/remote report; no models or GPU allocations."""
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter

OUT = Path('artifacts/pbs_recursive_20261118')
DOC = Path('docs/experiments/showdown_rank6/2026-11-18_11-00-00_compact_recursive_half_search.md')
rows = json.loads((OUT/'results.json').read_text())
# Compare compression to this implementation's uncompressed solve, so changes
# in arithmetic relative to the legacy reference do not contaminate this axis.
torch.set_num_threads(1)
d, _, _ = game55('cpu')
compression = []
for root in (0, 2, 5, 6):
    subset = [r for r in rows if r['mode']=='compression' and r['root']==root]
    full = next((r for r in subset if r['config']['mass_budget']==0), None)
    if full is None: continue
    saved = torch.load(OUT/'cases'/f"{full['key']}.pt", map_location='cpu', weights_only=False)
    x, y = saved['position']['x'], saved['position']['y']
    marginal = x*(y@d.T); marginal /= marginal.sum()
    for r in subset:
        p = torch.load(OUT/'cases'/f"{r['key']}.pt", map_location='cpu', weights_only=False)['root_policy']
        r['root_tv_to_same_uncompressed'] = float((.5*(p-saved['root_policy']).abs().sum(1)*marginal[0]).sum())
        compression.append(dict(root=root,budget=r['config']['mass_budget'],hands=r['hands'],
            discarded=r['discarded_mass'][0],seconds=r['total_seconds'],
            speedup=full['total_seconds']/r['total_seconds'],
            root_tv=r['root_tv_to_same_uncompressed']))
(OUT/'compression_summary.json').write_text(json.dumps(compression,indent=2))
figdir = Path('docs/figures'); figdir.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10, 'axes.spines.top':False, 'axes.spines.right':False})
fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
for col, root in enumerate((0, 2, 5)):
    for method, color in (('reach','#167d9a'), ('mixed','#d36d31')):
        rr = sorted([r for r in rows if r['mode']=='selection' and r['root']==root and r['method'].startswith(method+'_')],
                    key=lambda r:r['config']['selection_updates'])
        if not rr: continue
        x = [r['config']['selection_updates'] for r in rr]
        axes[0,col].plot(x, [100*r['root_tv_to_saved_full4'] for r in rr], 'o-', color=color,label=method)
        axes[1,col].plot(x, [r['total_seconds'] for r in rr], 'o-', color=color,label=method)
    axes[0,col].set_title(f'Saved PBS {root}')
    axes[0,col].set_ylim(bottom=0)
    for ax in axes[:,col]:
        ax.set_xscale('log',base=2);ax.set_xticks([4,8,16,32,64]);ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(which='major',alpha=.25);ax.minorticks_on();ax.grid(which='minor',alpha=.1)
    axes[1,col].set_xlabel('CFR updates per selection pass')
axes[0,0].set_ylabel('Root-policy TV from saved full4 (%)')
axes[1,0].set_ylabel('Total seconds, including selection')
axes[0,0].legend()
fig.suptitle('Cheap recursive selection · 512 final updates\nPolicy distance is a diagnostic, not exploitability')
fig.savefig(figdir/'pbs_recursive_selection_20261118.png',dpi=160);plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
for root,color in zip((0,2,5,6),('#167d9a','#d36d31','#5b51a6','#2b9258')):
    rr = sorted([r for r in rows if r['mode']=='compression' and r['root']==root],key=lambda r:r['config']['mass_budget'])
    if not rr: continue
    x=range(len(rr));labels=[f"{100*r['config']['mass_budget']:g}%" for r in rr]
    axes[0].plot(x,[r['total_seconds'] for r in rr],'o-',color=color,label=f'PBS {root}')
    axes[1].plot(x,[100*r['root_tv_to_same_uncompressed'] for r in rr],'o-',color=color,label=f'PBS {root}')
    for ax in axes:ax.set_xticks(list(x),labels)
for ax in axes:ax.grid(alpha=.25);ax.set_xlabel('Allowed discarded joint probability')
axes[0].set_ylabel('Four-ply solve seconds, 512 updates');axes[1].set_ylabel('Root TV from same uncompressed solve (%)')
axes[0].legend();fig.suptitle('Rectangular hand compression: cost and policy sensitivity')
fig.savefig(figdir/'pbs_recursive_compression_20261118.png',dpi=160);plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
names = [('d2_2_0_reach','2 ply'),('d4_4_0_reach','4 ply'),
    ('d2_6_16000_reach','2/4/6: reach, 16k'),('d2_6_16000_mixed','2/4/6: mixed, 16k'),
    ('d4_6_16000_reach','4/6: reach, 16k'),('d4_6_16000_mixed','4/6: mixed, 16k'),
    ('d4_6_64000_reach','4/6: reach, 64k'),('d4_6_64000_mixed','4/6: mixed, 64k')]
for ax,root in zip(axes.flatten(),(0,2,5,6)):
    rr={r['method']:r for r in rows if r['mode']=='depth' and r['root']==root}
    found=[(rr[k],label) for k,label in names if k in rr]
    setup=[r['compact_seconds']+r['final_setup_seconds']+sum(s['setup_seconds'] for s in r['stages']) for r,_ in found]
    select=[sum(s['solve_seconds']+s['selection_seconds'] for s in r['stages']) for r,_ in found]
    final=[r['final_seconds'] for r,_ in found];ii=range(len(found))
    ax.barh(ii,setup,color='#9aa8b7',label='Setup / compression')
    ax.barh(ii,select,left=setup,color='#d69a46',label='Selection passes')
    ax.barh(ii,final,left=[a+b for a,b in zip(setup,select)],color='#167d9a',label='Final CFR+')
    ax.set_yticks(list(ii),[label for _,label in found]);ax.invert_yaxis()
    ax.set_title(f'Saved PBS {root}');ax.set_xlabel('Seconds');ax.set_axisbelow(True);ax.grid(axis='x',alpha=.2)
axes[0,0].legend(fontsize=8,loc='lower right')
fig.suptitle('Cost of deeper trees: 512 final updates, 16 updates per selection pass\n16k / 64k are added public-edge budgets, not iteration counts')
fig.savefig(figdir/'pbs_recursive_depth_20261118.png',dpi=160);plt.close(fig)

section='''## Live screen figures

![Selection update count versus cost and local policy distance](../../figures/pbs_recursive_selection_20261118.png)

![Hand compression cost and policy sensitivity](../../figures/pbs_recursive_compression_20261118.png)

![Cost breakdown of recursive tree shapes](../../figures/pbs_recursive_depth_20261118.png)

These are fixed saved-PBS screens, not independent whole-game strength results.
The reference is the earlier 512-update full four-ply solution; six-ply policies
can legitimately differ from it. Zero discrepancy is not the objective of deeper
search. Float64 regression tests check mathematical equivalence; float32 batching
can change tie-breaking and does not promise bit-identical CFR trajectories.

The compression plot compares to the **same new engine without compression**.
Policy TV weights each own hand by its blocker-corrected root probability; it
does not bound losses after an opponent changes that root distribution.
'''
section+='\n| PBS | Omitted budget | Hands | Actual omitted mass | Seconds | Speedup | Root TV |\n|---|---|---|---|---|---|---|\n'
for r in sorted(compression,key=lambda r:(r['root'],r['budget'])):
    section+=f"| {r['root']} | {100*r['budget']:g}% | {r['hands'][0]} x {r['hands'][1]} | {100*r['discarded']:.5f}% | {r['seconds']:.2f} | {r['speedup']:.2f}x | {100*r['root_tv']:.4f}% |\n"
text=DOC.read_text(encoding='utf8');marker='\n<!-- recursive-figures -->\n'
end='\n<!-- /recursive-figures -->\n'
if marker in text:
    before,rest=text.split(marker,1)
    after=rest.split(end,1)[1] if end in rest else ''
    text=before+marker+section+end+after
else:text+=marker+section+end
DOC.write_text(text,encoding='utf8')
print(json.dumps(dict(cases=len(rows),report=str(DOC))))
