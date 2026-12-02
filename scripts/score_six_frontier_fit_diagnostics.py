"""Read-only training-error check after matrix selection; no new labels or fit.

Compare the same frozen banks on training originals, training augmentations,
and selection validation. Batch by claim, masking padded rows in summaries.
This is not an independent test or a policy-strength score.
"""
from collections import defaultdict
import argparse, gc, json, time, hashlib
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT, SOURCE, atomic
from scripts.label_six_frontier import setup
from scripts.pbs_grouped_continuation_fit import GroupedFit
from scripts.fit_pbs_continuation_games import data_tensors, stack_data


@torch.no_grad()
def main(device='cuda'):
    start=time.perf_counter()
    selected=json.loads((OUT/'matrix_selection.json').read_text())['selected']
    assert hashlib.sha256(open(selected['model'],'rb').read()).hexdigest()==selected['sha256']
    if device=='cpu':
        meta=json.loads((SOURCE/'manifest.json').read_text())
        env=torch.load(SOURCE/meta['environment']['file'],map_location='cpu',weights_only=True)
        d,t,old_experts=env['d'],env['truth'],env['experts'];torch.set_num_threads(2)
    else:
        d,t,counts,old=setup();old_experts=old.experts;torch.set_num_threads(4)
    fitted=torch.load(selected['model'],map_location=d.device,weights_only=False)['experts']
    by=defaultdict(list)
    for p in sorted((OUT/'labels/e65536_u512/rows').glob('*.pt')):
        r=torch.load(p,map_location='cpu',weights_only=False);by[r['last']].append(r)
    base=old_experts.mean((1,2));claims=sorted(by);records=[]
    for begin in range(0,len(claims),8):
        cc=claims[begin:begin+8];model=GroupedFit(d,t,base,cc,'game')
        for offset in range(0,max(len(by[c]) for c in cc),32):
            # Repeat arbitrary valid rows only to maintain a rectangular batch.
            # Repeated entries are discarded, not counted in any statistic.
            parts=[[by[c][(offset+i)%len(by[c])] for i in range(32)] for c in cc]
            data=stack_data([data_tensors(d,rr) for rr in parts])
            scored=[]
            for bank in (old_experts,fitted):
                model.experts.copy_(bank[cc]);pred,info=model.predict(data['x'],data['y'],updates=256,details=True)
                e=(pred-data['target']).square()
                scored.append(torch.stack(((e*data['posterior']).sum(-1),
                                           (e*data['weights']).sum(-1),info['gap']),-1).cpu())
            for j,c in enumerate(cc):
                for i in range(min(32,max(0,len(by[c])-offset))):
                    r=by[c][offset+i]
                    category='validation' if r['family']=='valid' else ('training_original' if r['kind']=='original' else 'training_augmented')
                    records.append(dict(claim=c,key=r['key'],category=category,
                        original=scored[0][j,i].tolist(),refitted=scored[1][j,i].tolist()))
            del data,scored,pred,info,e
        del model;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        print(json.dumps(dict(claims=cc,scored=len(records),seconds=time.perf_counter()-start)),flush=True)
    def summarize(rows):
        a=np.array([r['original'] for r in rows]);b=np.array([r['refitted'] for r in rows])
        return dict(n=len(rows),original_rmse=float(np.sqrt(a[:,0].mean())),
            refitted_rmse=float(np.sqrt(b[:,0].mean())),
            original_fit_rmse=float(np.sqrt(a[:,1].mean())),refitted_fit_rmse=float(np.sqrt(b[:,1].mean())),
            original_inner_gap=float(a[:,2].mean()),refitted_inner_gap=float(b[:,2].mean()))
    assert len(records)==sum(map(len,by.values())) and len({r['key'] for r in records})==len(records)
    result=dict(model_sha256=selected['sha256'],updates=256,device=device,seconds=time.perf_counter()-start,
        categories={k:summarize([r for r in records if r['category']==k]) for k in sorted({r['category'] for r in records})},
        claims={str(c):{k:summarize(rr) for k in sorted({r['category'] for r in records})
                       if (rr:=[r for r in records if r['claim']==c and r['category']==k])} for c in claims},
        note='Uniform over distinct labeled PBSs within each category, not frontier-frequency weighted. Training errors are descriptive; independent held-out test is separate.')
    if device=='cpu':
        reference=json.loads((OUT/'fits/e65536_u512_warm/report.json').read_text())
        errors=[]
        for r in reference['claims']:
            got=result['claims'][str(r['claim'])]['validation']
            errors.extend([abs(got['original_rmse']-r['baseline']['weighted_rmse']),
                           abs(got['refitted_rmse']-r['selected']['weighted_rmse'])])
        result['max_validation_rmse_difference_vs_gpu']=max(errors)
        assert max(errors)<1e-3,'CPU/GPU prediction discrepancy requires investigation'
    atomic(OUT/'fit_generalization_diagnostics.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='claims'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cuda');main(p.parse_args().device)
