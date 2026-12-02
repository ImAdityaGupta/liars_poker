"""Locate precision sensitivity in posterior versus counterfactual hand targets."""
import json
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.fit_pbs_continuation_games import data_tensors

def main():
    torch.set_num_threads(4)
    meta=json.loads((SOURCE/'manifest.json').read_text());env=torch.load(SOURCE/meta['environment']['file'],weights_only=True)
    d=env['d'];reports=[]
    for last in (16,28,44):
        base=torch.load(OUT/f'tensor_calibration/c{last}_fp32.pt',weights_only=False);h=len(d)
        rows=[dict(r,v0=base['values'][i,:h],v1=base['values'][i,h:]) for i,r in enumerate(base['rows'])]
        data=data_tensors(d,rows);post=data['posterior'];rare=post<1e-5
        for kind in ('tf32','tensor_leaf','tensor_all'):
            alt=torch.load(OUT/f'tensor_calibration/c{last}_{kind}.pt',weights_only=False)
            delta=(alt['values']-base['values']).abs();err=delta.square()
            row=dict(last=last,kind=kind,posterior_rmse=float((err*post).sum(1).mean().sqrt()),
                fit_rmse=float((err*data['weights']).sum(1).mean().sqrt()),
                max_abs=float(delta.max()),max_common_abs=float(delta[~rare].max()),
                rare_share_of_squared_error=float(err[rare].sum()/err.sum()),
                speedup=base['report']['seconds']/alt['report']['seconds'])
            reports.append(row)
    atomic(OUT/'tensor_teacher_audit.json',reports);print(json.dumps(reports,indent=2))

if __name__=='__main__':main()
