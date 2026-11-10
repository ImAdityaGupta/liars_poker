"""Read-only CPU audit of PBS labels and selected-model errors by claim."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs18_core import ValueNet,game18
torch.set_num_threads(1)
ap=argparse.ArgumentParser();ap.add_argument('root');a=ap.parse_args();root=Path(a.root)
data=torch.load(root/'dataset.pt',map_location='cpu',weights_only=True)
d,t,c=game18();result={}
for split,row in data.items():
    if not isinstance(row,dict):continue
    result[split]=dict(n=len(row['x']),target_min=min(float(row['v0'].min()),float(row['v1'].min())),
                      target_max=max(float(row['v0'].max()),float(row['v1'].max())),teacher_gap_max=float(row['gap'].max()))
for name in ('direct_heads','centred_residual'):
    path=root/f'{name}.pt'
    if not path.exists():continue
    state=torch.load(path,map_location='cpu',weights_only=True)
    net=ValueNet(d,t,c,width=state['width'],residual=state['residual']);net.load_state_dict(state['model']);net.eval()
    row=data['test']
    with torch.no_grad():
        values=net(row['last'],row['x'],row['y'],row['actor']);m=net.marginals(row['x'],row['y'])
        error=sum(((values[s]-row['v'+str(s)]).square()*m[s]).sum(1) for s in (0,1))/2
        groups=[]
        for last in row['last'].unique().tolist():
            mask=row['last']==last
            groups.append(dict(last=last,n=int(mask.sum()),weighted_rmse=float(error[mask].mean().sqrt()),max_root_rmse=float(error[mask].max().sqrt())))
        worst=int(error.argmax())
        result[name]=dict(groups=groups,worst={k:row[k][worst].tolist() for k in ('last','actor','x','y','v0','v1','gap')},
                          worst_prediction=[v[worst].tolist() for v in values])
(root/'value_audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
