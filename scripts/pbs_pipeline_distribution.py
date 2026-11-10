"""Read saved shards sequentially; summarize label coverage without GPU work."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_query_learning import Replay
from scripts.run_pbs30 import atomic_json
torch.set_num_threads(1)
root=Path('artifacts/pbs55_fresh_data_20261108');out=Path('artifacts/pbs55_pipeline_20261109')
results=[]
for path in sorted(root.glob('queries*.pt')):
    z=torch.load(path,map_location='cpu',weights_only=False)
    if 'last' not in z:
        print({'file':path.name,'keys':list(z)},flush=True);continue
    counts=torch.bincount(z['last']+1,minlength=70)
    top=torch.argsort(counts,descending=True)[:5]
    results.append(dict(file=path.name,rows=len(z['last']),claims=int((counts>0).sum()),
        top=[dict(last=int(i)-1,rows=int(counts[i])) for i in top if counts[i]>0],
        top_share=float(counts.max()/counts.sum()),
        stages=[int((z['last']<23).sum()),int(((z['last']>=23)&(z['last']<46)).sum()),int((z['last']>=46).sum())]))
cp=torch.load(root/'checkpoint.pt',map_location='cpu',weights_only=False)
replay=Replay();replay.load_state_dict(cp['replay']);d=replay.data;w=replay.weights(cp['active']['round'])
coverage=[]
for last in range(-1,69):
    mask=d['last']==last
    coverage.append(dict(last=last,rows=int(mask.sum()),mass=float(w[mask].sum()),
        query_rows=int((mask&(d['source']==1)).sum()),query_mass=float(w[mask&(d['source']==1)].sum())))
result=dict(query_rounds=results,coverage=coverage)
atomic_json(out/'distribution.json',result)
print(json.dumps(dict(rounds=len(results),median_claims=float(torch.tensor([r['claims'] for r in results]).median()),
    mean_top_share=sum(r['top_share'] for r in results)/max(1,len(results)),last_rounds=results[-6:],
    top_fitting_claims=sorted(coverage,key=lambda r:r['mass'],reverse=True)[:10])),flush=True)
