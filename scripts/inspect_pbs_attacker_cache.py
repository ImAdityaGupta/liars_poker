"""Read-only diagnostics of preserved attacker construction inputs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import numpy as np
import torch
from scripts.run_pbs_surrogate_audit import SOURCE,OUT,open_db,read

out={}
for tag in ('HALF0','GSG','A011'):
    inputs=torch.load(SOURCE/'preserved_openings'/tag/'query_inputs.pt',map_location='cpu',weights_only=False)
    roots={(r['seat'],int(r['root'])) for r in inputs};lookup={(r['seat'],int(r['root']),r['particle']):r for r in inputs}
    db=open_db(tag,0);rows=[]
    for (hid,) in db.execute("SELECT hid FROM block_arrays WHERE kind='decision'"):
        h=int(hid,16)
        if h.bit_count()!=3:continue
        choice,q=read(db,'decision',h)
        rows.append(dict(history=str(h),claims=[i for i in range(69) if h>>i&1],
            calls=float((choice==0).mean()),best_mean=float(q.max(1).mean()),call_loss=float((q.max(1)-q[:,0]).mean()),
            children=69-h.bit_length(),input_children=sum((0,h|(1<<a)) in roots for a in range(h.bit_length(),69)),
            complete_children=sum(all((0,h|(1<<a),p) in lookup for p in range(8)) for a in range(h.bit_length(),69)),
            choices=dict(zip(*[v.tolist() for v in np.unique(choice,return_counts=True)]))))
    out[tag]=dict(inputs=len(inputs),roots=len(roots),rows=rows)
print(json.dumps(out,indent=2));(OUT/'cache_structure.json').write_text(json.dumps(out,indent=2))
