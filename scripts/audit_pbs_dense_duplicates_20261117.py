"""Read-only CPU audit of exact repeated PBS inputs in the saved learner replay."""
import collections
import hashlib
import json
from pathlib import Path
import time
import torch

torch.set_num_threads(1)
start=time.perf_counter()
root=Path('artifacts/pbs_dense_data_20261116')
checkpoint=torch.load(root/'checkpoint.pt',map_location='cpu',weights_only=False)
data=checkpoint['replay']['data']
x,y=data['x'].numpy(),data['y'].numpy()
groups={}
for i in range(len(x)):
    birth=int(data['birth'][i]);last=int(data['last'][i]);actor=int(data['actor'][i])
    history=int(data['history_lo'][i])|(int(data['history_hi'][i])<<62)
    key=(birth,history.bit_count())
    group=groups.setdefault(key,dict(rows=0,histories=set(),pbs=set(),teacher_inputs=set()))
    digest=hashlib.sha256(bytes([last,actor])+x[i].tobytes()+y[i].tobytes()).digest()
    group['rows']+=1;group['histories'].add(history);group['pbs'].add(digest)
    group['teacher_inputs'].add((digest,int(data['teacher_updates'][i])))
rows=[dict(cycle=k[0],ply=k[1],rows=g['rows'],public_histories=len(g['histories']),
           exact_pbs=len(g['pbs']),exact_teacher_inputs=len(g['teacher_inputs']),
           duplicate_fraction=1-len(g['teacher_inputs'])/g['rows']) for k,g in sorted(groups.items())]
out=dict(active=checkpoint['active'],replay_rows=len(x),groups=rows,seconds=time.perf_counter()-start,
         caveat='Exact repeated inputs within the same frozen collection teacher and update budget. This does not establish strategic equivalence of different PBSs.')
path=Path('artifacts/pbs_n006_precision_20261117/replay_duplicates.json')
path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
