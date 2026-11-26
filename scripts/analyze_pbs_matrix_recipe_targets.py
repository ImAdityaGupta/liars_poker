"""Read-only CPU analysis of the matched GPU teacher labels."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.pbs55_runtime import game55

STUDY=ROOT/'artifacts/pbs_sog_learning_lab_20261121/matrix_recipe_screen_20261122'


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    files=list((STUDY/'targets').glob('*.pt'));assert files
    sets={f.stem:torch.load(f,map_location='cpu',weights_only=False) for f in files}
    if 'current' not in sets:return
    d,_,_=game55('cpu');base={r['key']:r for r in sets['current']};result={}
    for name,rows in sets.items():
        if name=='current':continue
        groups={}
        for r in rows:
            old=base[r['key']];x,y=r['x'],r['y'];m0,m1=y@d.T,x@d
            weight=torch.cat((x*m0,y*m1));joint_mass=float(weight.sum())
            if joint_mass>0:weight/=joint_mass
            diff=torch.cat([r[f'v{s}']-old[f'v{s}'] for s in (0,1)])
            zero=torch.cat((x==0,y==0))
            entry=dict(posterior_mse=float((diff.square()*weight).sum()) if joint_mass>0 else None,uniform_mse=float(diff.square().mean()),
                zero_fraction=float(zero.float().mean()),off_support_max=float(diff[zero].abs().max()) if zero.any() else 0.,
                supported_max=float(diff[~zero].abs().max()) if (~zero).any() else 0.)
            for key in ('all',f'actor{r["actor"]}',f'ply{r["ply"]}',f'claims{(r["last"]//16)*16}-{(r["last"]//16+1)*16-1}'):
                groups.setdefault(key,[]).append(entry)
        result[name]={key:dict(n=len(v),joint_supported=sum(r['posterior_mse'] is not None for r in v),
            posterior_rmse=(sum(r['posterior_mse'] for r in v if r['posterior_mse'] is not None)/
                sum(r['posterior_mse'] is not None for r in v))**.5 if any(r['posterior_mse'] is not None for r in v) else None,
            uniform_rmse=(sum(r['uniform_mse'] for r in v)/len(v))**.5,
            zero_fraction=sum(r['zero_fraction'] for r in v)/len(v),
            off_support_max=max(r['off_support_max'] for r in v),supported_max=max(r['supported_max'] for r in v))
            for key,v in groups.items()}
    (STUDY/'target_details.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    aggregate_path=STUDY/'targets/result.json'
    if aggregate_path.exists():
        original=aggregate_path.read_text();aggregate=json.loads(original)
        backup=aggregate_path.with_name('result_initial_metric.json')
        if not backup.exists():backup.write_text(original)
        for name,values in result.items():
            aggregate['comparisons'][name]={k:values['all'][k] for k in ('joint_supported','posterior_rmse','uniform_rmse')}
        aggregate['posterior_definition']='Average over inputs with positive compatible joint mass; uniform metric retains all inputs'
        aggregate_path.write_text(json.dumps(aggregate,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
