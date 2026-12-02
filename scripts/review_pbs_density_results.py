"""Paired descriptive uncertainty on locally mirrored, held-out range errors."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
data=json.loads((root/'docs/data/pbs_context_research_20261126.json').read_text(encoding='utf8'))
models=data['density_transfer']['models'];n=data['density_transfer']['roots']
ids=np.random.default_rng(26112699).integers(n,size=(20000,n));out={}
for name,reference in [('actor2_opponent2','dense_512'),('actor4_opponent4','dense_512'),('actor4_opponent4','actor2_opponent2')]:
    a=np.asarray(models[name]['mse']);b=np.asarray(models[reference]['mse'])
    diff=np.sqrt(a[ids].mean(1))-np.sqrt(b[ids].mean(1))
    out[name+'_vs_'+reference]=dict(difference=float(np.sqrt(a.mean())-np.sqrt(b.mean())),
        relative_reduction=1-float(np.sqrt(a.mean()/b.mean())),ci95=np.quantile(diff,[.025,.975]).tolist())
out['interpretation']='Paired bootstrap over 32 fresh real histories at one claim. Predictive accuracy, not whole-game strength; exploratory model comparison.'
(root/'docs/data/pbs_density_review_20261126.json').write_text(json.dumps(out,indent=2),encoding='utf8')
print(json.dumps(out,indent=2))
