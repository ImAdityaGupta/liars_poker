"""Inspect which public frontiers a fixed compute budget covers; CPU only."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
torch.set_num_threads(1)
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scripts.pbs_selective_frontier import select_frontiers
from scripts.run_pbs30 import atomic_json

out=Path('artifacts/pbs_expansion_coverage_20261118');out.mkdir(parents=True,exist_ok=True)
fig,axes=plt.subplots(3,4,figsize=(13,9),layout='constrained');records=[]
for index in range(3):
    saved=torch.load(f'artifacts/pbs_frontier_cost_20261118/root_{index:03d}.pt',map_location='cpu',weights_only=False)
    f=saved['features'];last=saved['position']['last'];masks=f['masks'];budget=int(f['cost'].sum()*.1)
    n=68-last;mass=np.full((n,n),np.nan);coordinates=[]
    for i,m in enumerate(masks):
        bits=[j for j in range(n) if m&(1<<j)];assert len(bits)==2
        a,b=bits;coordinates.append((a,b));mass[b,a]=float(f['reach'][0,i])
    total=float(f['reach'].sum());cf_total=float(f['cfmax'].sum());summary=[]
    reach_plot=axes[index,0].imshow(np.log10(np.maximum(mass,1e-10)),origin='lower',vmin=-10,vmax=0,cmap='viridis',
        extent=(last+1.5,69.5,last+1.5,69.5),aspect='equal')
    axes[index,0].set_title(f'PBS {chr(65+index)}: log10 joint reach')
    for col,method in enumerate(('reach','cf','random'),1):
        selected=select_frontiers(f,len(masks),method,seed=1818+index,edge_budget=budget);chosen=set(selected)
        ids=[i for i,m in enumerate(masks) if m in chosen];grid=np.full_like(mass,np.nan)
        for i,(a,b) in enumerate(coordinates):grid[b,a]=int(masks[i] in chosen)
        selected_mass=float(f['reach'][0,ids].sum());cf_mass=float(f['cfmax'][0,ids].sum())
        summary.append(dict(method=method,selected=len(ids),frontiers=len(masks),added_edges=int(f['cost'][ids].sum()),
            joint_reach_total=total,joint_reach_covered=selected_mass,
            fraction_frontier_reach=selected_mass/max(total,1e-30),fraction_cf_score=cf_mass/max(cf_total,1e-30)))
        axes[index,col].imshow(grid,origin='lower',vmin=0,vmax=1,cmap='Blues',
            extent=(last+1.5,69.5,last+1.5,69.5),aspect='equal')
        axes[index,col].set_title(f'{method}: {100*selected_mass/max(total,1e-30):.1f}% frontier reach')
    for ax in axes[index]:
        ax.set(xlabel='First raise (1-based claim)',ylabel='Opponent raise (1-based claim)')
        for boundary in (27.5,33.5,63.5):
            if boundary>last+1.5:ax.axhline(boundary,color='#999',lw=.6);ax.axvline(boundary,color='#999',lw=.6)
    records.append(dict(root=index,last=last,comparisons=summary))
fig.suptitle('Where does 10% of the added-edge budget go?\nAll actions remain; blue cells receive two extra plies. Lines separate claim categories.')
fig.savefig('docs/figures/pbs_expansion_coverage_20261118.png',dpi=170);plt.close(fig)
atomic_json(out/'results.json',records)
print(json.dumps(records,indent=2))
