"""Compact figures from saved data-size and actual-query coverage diagnostics."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
def read(name):return [json.loads(s) for s in (OUT/name).read_text().splitlines() if s.strip()]
base=read('events.jsonl');expanded=read('expanded_events.jsonl');coverage=read('coverage_events.jsonl')
fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
for arch,col,label in [('small','#087f8c','One hidden layer, 128 units'),('large','#7540a1','Three hidden layers, 512 units')]:
    ys=[]
    for rows,key in [(base,'valid'),(expanded,'fixed_valid')]:
        ys.append([r[key]['weighted_rmse'] for r in rows if r.get('stage')=='fit' and r.get('arch')==arch and r.get('step')==8000])
    means=np.array([np.mean(y) for y in ys]);errs=np.array([[np.mean(y)-min(y) for y in ys],[max(y)-np.mean(y) for y in ys]])
    axes[0].errorbar([1024,6268],means,yerr=errs,marker='o',lw=2,capsize=5,color=col,label=label)
axes[0].axhline(.317313939,color='#bd5126',ls='--',label='HALF baseline, no fitting')
axes[0].set(xscale='log',xlabel='Available teacher-labelled PBS inputs',ylabel='Posterior-weighted RMSE',ylim=(.28,.46),title='More data helps on the same 207 held-out inputs')
axes[0].set_xticks([1024,6268],['1,024','6,268']);axes[0].minorticks_off();axes[0].legend(fontsize=8)
for tag,col,label in [('call','#516573','CALL reference'),('small_211101','#087f8c','First fitted small model')]:
    rr=[r for r in coverage if r.get('stage')=='capture' and r.get('model')==tag]
    axes[1].plot([r['update'] for r in rr],[100*r['excluded_cf_weight_share'] for r in rr],marker='o',color=col,label=label)
axes[1].set(xlabel='Opening CFR+ update',ylabel='Excluded counterfactual weight (%)',ylim=(0,40),title='Zero joint reach concealed live deviation queries')
axes[1].set_xticks([0,1024,2048,3072,4096],['0','1,024','2,048','3,072','4,096']);axes[1].legend(fontsize=9)
for ax in axes:ax.grid(True,alpha=.2)
fig.suptitle('Learning laboratory: data quantity and data coverage',fontsize=14)
fig.text(.5,-.025,'Left: seed range, not a confidence interval. Right: diagnostic counterfactual weight, not percentage of games.',ha='center',fontsize=9)
path=ROOT/'docs/figures/pbs_sog_lab_coverage_20261121.png';fig.savefig(path,dpi=170,bbox_inches='tight');print(path)
