"""One independent prediction test of the already-selected matrix bank."""
import gc,json,hashlib
import numpy as np
import torch
from scripts.pbs_six_frontier_study import OUT,atomic,save
from scripts.label_six_frontier import setup
from scripts.pbs_grouped_continuation_fit import GroupedFit
from scripts.fit_pbs_continuation_games import data_tensors,stack_data

@torch.no_grad()
def main(test_tag='holdout',label_tag='holdout'):
    assert test_tag.replace('_','').isalnum() and label_tag.replace('_','').isalnum()
    test=OUT/test_tag
    selection=json.loads((test/'selection.json').read_text())
    bank=json.loads((OUT/'matrix_selection.json').read_text())['selected']
    assert bank['sha256']==selection['selected_model_sha256']
    assert hashlib.sha256(open(bank['model'],'rb').read()).hexdigest()==bank['sha256']
    folder=OUT/f'labels/e65536_u512_{label_tag}';complete=json.loads((folder/'complete.json').read_text())
    assert complete['rows']==selection['unique']
    rows=[torch.load(p,map_location='cpu',weights_only=False) for p in (folder/'rows').glob('*.pt')]
    assert len(rows)==selection['unique'];by={}
    for r in rows:by.setdefault(r['last'],[]).append(r)
    d,t,counts,old=setup();fitted=torch.load(bank['model'],map_location=d.device,weights_only=False)['experts']
    secondary_path=test/'secondary_comparison.json'
    secondary=json.loads(secondary_path.read_text()) if secondary_path.exists() else None
    names=['original','refitted'];banks=[old.experts,fitted]
    if secondary:
        assert hashlib.sha256(open(secondary['model'],'rb').read()).hexdigest()==secondary['sha256']
        names.append('originals_only')
        banks.append(torch.load(secondary['model'],map_location=d.device,weights_only=False)['experts'])
    base=old.experts.mean((1,2));claims=sorted(by);scored={}
    for start in range(0,len(claims),8):
        cc=claims[start:start+8];n=max(len(by[c]) for c in cc)
        data=stack_data([data_tensors(d,[by[c][i%len(by[c])] for i in range(n)]) for c in cc])
        model=GroupedFit(d,t,base,cc,'game');predictions=[]
        for experts in banks:
            model.experts.copy_(experts[cc]);predictions.append(model.predict(data['x'],data['y'],updates=256).cpu())
        target=data['target'].cpu();post=data['posterior'].cpu();weight=data['weights'].cpu()
        errors=[(p-target).square() for p in predictions]
        for j,c in enumerate(cc):
            for i,r in enumerate(by[c]):
                entry=dict(claim=c,history=r['source_history'],key=r['key'])
                for name,e in zip(names,errors):
                    entry[name]=dict(posterior_mse=float((e[j,i]*post[j,i]).sum()),
                        fit_mse=float((e[j,i]*weight[j,i]).sum()),
                        actor_mse=float((e[j,i,:len(d)]*post[j,i,:len(d)]).sum()*2),
                        other_mse=float((e[j,i,len(d):]*post[j,i,len(d):]).sum()*2))
                scored[r['key']]=entry
        save(test/f'predictions_{cc[0]:02d}.pt',dict(claims=cc,**dict(zip(names,predictions)),target=target))
        del model,data,predictions,target,post,weight,errors;gc.collect();torch.cuda.empty_cache()
    sample=[scored[k] for k in selection['keys']]
    rng=np.random.default_rng(202612010843);draw=rng.integers(len(sample),size=(10000,len(sample)));metrics={}
    for metric in ('posterior_mse','fit_mse','actor_mse','other_mse'):
        a=np.array([r['original'][metric] for r in sample]);b=np.array([r['refitted'][metric] for r in sample])
        oldrmse=float(np.sqrt(a.mean()));newrmse=float(np.sqrt(b.mean()))
        gain=1-np.sqrt(b[draw].mean(1))/np.maximum(np.sqrt(a[draw].mean(1)),1e-30)
        metrics[metric.replace('_mse','_rmse')]=dict(original=oldrmse,refitted=newrmse,
            reduction_percent=100*(1-newrmse/oldrmse),bootstrap_reduction_ci95=(100*np.quantile(gain,[.025,.975])).tolist())
    comparisons={}
    if secondary:
        for label,left,right in (('originals_only_vs_original','original','originals_only'),
                                 ('augmentation_vs_originals_only','originals_only','refitted')):
            a=np.array([r[left]['posterior_mse'] for r in sample]);b=np.array([r[right]['posterior_mse'] for r in sample])
            gain=1-np.sqrt(b[draw].mean(1))/np.maximum(np.sqrt(a[draw].mean(1)),1e-30)
            comparisons[label]=dict(left_rmse=float(np.sqrt(a.mean())),right_rmse=float(np.sqrt(b.mean())),
                reduction_percent=float(100*(1-np.sqrt(b.mean()/a.mean()))),
                bootstrap_reduction_ci95=(100*np.quantile(gain,[.025,.975])).tolist())
    result=dict(draws=len(sample),unique=len(scored),model_sha256=bank['sha256'],metrics=metrics,
        secondary=secondary,secondary_comparisons=comparisons,
        rows=list(scored.values()),caveat=selection['caveat'],
        teacher_note='Same frozen training-selected 64k trees,512 CFR updates,original continuation leaves. This tests teacher-target generalization, not true continuation accuracy or playing strength.')
    atomic(test/'result.json',result);print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--test-tag',default='holdout');p.add_argument('--label-tag',default='holdout')
    a=p.parse_args();main(a.test_tag,a.label_tag)
