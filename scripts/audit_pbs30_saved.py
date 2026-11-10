"""Read-only checks of saved training rounds, target support and recovery state."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs30_runtime import game30

torch.set_num_threads(1);out=Path('artifacts/pbs30_20261104/main');d,_,_=game30();d=d.double()
for path in sorted(out.glob('targets*.pt')):
    data=torch.load(path,map_location='cpu',weights_only=False)
    joint=(data['x'].double()*(data['y'].double()@d.T)).sum(1)
    finite=all(bool(torch.isfinite(data[k]).all()) for k in ('x','y','v0','v1'))
    print(json.dumps(dict(file=path.name,rows=len(joint),impossible_joint=int((joint==0).sum()),finite=finite)),flush=True)
state=torch.load(out/'checkpoint.pt',map_location='cpu',weights_only=False)
print(json.dumps(dict(active=state['active'],replay_rounds=len(state['replay']),
    optimizer_steps=sorted(set(float(v['step']) for v in state['optimizer']['state'].values())),
    recent_rounds=[dict(round=r['round'],seconds=r['collection']['seconds'],targets=r['collection']['targets'],
                        impossible_joint=r['collection'].get('impossible_joint'),rmse=r['fit']['rmse']['all'])
                   for r in state['history'][-4:]])),flush=True)
