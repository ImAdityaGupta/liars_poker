"""Fit separate 2x2 banks on new actual/augmented ranges; preserve frozen bank."""
import argparse,gc,time,json,hashlib
import torch
from scripts.pbs_six_frontier_study import OUT,save,atomic,event
from scripts.label_six_frontier import setup
from scripts.pbs_grouped_continuation_fit import GroupedFit,FitGraph
from scripts.fit_pbs_continuation_games import data_tensors,metrics,stack_data

class ReferenceFit(FitGraph):
    def step(self):
        ix=torch.randint(self.data['x'].shape[1],(self.model.g,self.batch),device=self.model.deal.device)
        x,y,target,weights=[self.data[k][self.groups,ix] for k in ('x','y','target','weights')]
        self.opt.zero_grad(set_to_none=True);pred=self.model.predict(x,y)
        self.loss=((pred-target).square()*weights).sum(-1).mean(1)+.001*(self.model.experts-self.model.reference).square().mean((1,2,3,4))
        self.loss.sum().backward();grad=self.model.experts.grad
        norm=grad.square().sum((1,2,3,4),keepdim=True).sqrt();grad.mul_((5/norm.clamp_min(1e-12)).clamp_max(1))
        self.opt.step()
        with torch.no_grad():self.model.experts.clamp_(-1,1)

def balanced_rows(rows,n=512):
    original=[r for r in rows if r['kind']=='original'];aug=[r for r in rows if r['kind']!='original']
    if not original:return [rows[i%len(rows)] for i in range(n)]
    if not aug:aug=original
    return [rr[i%len(rr)] for rr in (original,aug) for i in range(n//2)]

@torch.no_grad()
def assess(model,data,steps=256,return_predictions=False):
    if 'sample_weights' not in data:
        assert not return_predictions
        return metrics(model,data,updates=steps)
    pred,info=model.predict(data['x'],data['y'],updates=steps,details=True)
    err=(pred-data['target']).square();w=data['sample_weights']
    posterior=(err*data['posterior']).sum(-1)
    fitted=(err*data['weights']).sum(-1)
    heads=(err*data['posterior']).view(model.g,-1,2,model.h).sum(-1)*2
    report=[dict(weighted_rmse=float((posterior[i]*w[i]).sum().sqrt()),
        fit_rmse=float((fitted[i]*w[i]).sum().sqrt()),
        actor_rmse=float((heads[i,:,0]*w[i]).sum().sqrt()),
        other_rmse=float((heads[i,:,1]*w[i]).sum().sqrt()),
        inner_gap_mean=float((info['gap'][i]*w[i]).sum())) for i in range(model.g)]
    return (report,pred) if return_predictions else report

def fit(edges,updates,steps,kind,only_claims=None,fit_tag='',original_only=False):
    d,t,c,net=setup();rows=[torch.load(p,weights_only=False) for p in (OUT/f'labels/e{edges}_u{updates}/rows').glob('*.pt')]
    by={}
    for r in rows:by.setdefault(r['last'],{'train':[],'valid':[]})[r['family']].append(r)
    if original_only:
        assert fit_tag,'Original-only comparisons need a separate fit destination'
        for v in by.values():v['train']=[r for r in v['train'] if r['kind']=='original']
    claims=[k for k,v in sorted(by.items()) if len(v['train'])>=8 and len(v['valid'])>=4]
    if only_claims is not None:claims=[k for k in claims if k in only_claims]
    assert claims,'No claim has enough training and validation data'
    data_hash=hashlib.sha256()
    for r in sorted(rows,key=lambda r:r['key']):
        data_hash.update(r['key'].encode());data_hash.update(r['v0'].numpy().tobytes());data_hash.update(r['v1'].numpy().tobytes())
    source_hash=hashlib.sha256(net.experts.detach().cpu().numpy().tobytes()).hexdigest()
    signature=dict(label_sha256=data_hash.hexdigest(),source_matrix_sha256=source_hash,
        kind=kind,original_only=original_only,steps=steps,version='equal_validation_weight_v2')
    suffix=('_'+fit_tag) if fit_tag else ''
    folder=OUT/f'fits/e{edges}_u{updates}_{kind}{suffix}';allm=net.experts.detach().clone();base=allm.mean((1,2));reports=[];began=time.perf_counter()
    for start in range(0,len(claims),8):
        cc=claims[start:start+8];groupfile=folder/f'group_{cc[0]:02d}.pt'
        if groupfile.exists():
            old=torch.load(groupfile,map_location=d.device,weights_only=False)
            assert old['steps']==steps,'Use a separate fit destination for a different training budget'
            assert old.get('signature')==signature,'Saved fitting group belongs to a different dataset or recipe'
            allm[cc]=old['selected'];reports.extend(old['reports']);continue
        train=stack_data([data_tensors(d,balanced_rows(by[k]['train'])) for k in cc])
        # Pad for batching, then undo repeated-row multiplicity exactly in scores.
        n=max(len(by[k]['valid']) for k in cc)
        valid=stack_data([data_tensors(d,[by[k]['valid'][i%len(by[k]['valid'])] for i in range(n)]) for k in cc])
        vw=[]
        for k in cc:
            count=len(by[k]['valid']);ix=torch.arange(n,device=d.device)%count
            frequency=torch.bincount(ix,minlength=count)
            vw.append(1/frequency[ix].to(d.dtype)/count)
        valid['sample_weights']=torch.stack(vw)
        torch.manual_seed(2026120103+cc[0]);model=GroupedFit(d,t,base,cc,'game')
        model.register_buffer('reference',net.experts[cc].detach().clone())
        if kind=='warm':
            with torch.no_grad():model.experts.copy_(model.reference)
        baseline_model=GroupedFit(d,t,base,cc,'game')
        with torch.no_grad():baseline_model.experts.copy_(model.reference)
        baseline,baseline_pred=assess(baseline_model,valid,return_predictions=True);del baseline_model
        best=assess(model,valid,64);selected=model.experts.detach().clone();beststep=[0]*len(cc);curve=[]
        graph=ReferenceFit(model,train,lr=.0003,graph=True)
        for step in range(0,steps,500):
            graph.advance(min(500,steps-step));done=min(step+500,steps);score=assess(model,valid,64)
            for j,v in enumerate(score):
                if v['weighted_rmse']<best[j]['weighted_rmse']:
                    best[j]=v;beststep[j]=done;selected[j].copy_(model.experts[j].detach())
            event(stage='matrix_fitting',arm=kind,fit_tag=fit_tag,original_only=original_only,claims=cc,step=done,steps=steps,validation_rmse=sum(v['weighted_rmse'] for v in score)/len(cc),baseline_rmse=sum(v['weighted_rmse'] for v in baseline)/len(cc))
            curve.append(dict(step=done,validation=score));atomic(folder/f'curve_{cc[0]:02d}.json',curve)
            if not bool(torch.isfinite(graph.loss).all()):raise ValueError('Nonfinite fit')
        graph.close()
        with torch.no_grad():model.experts.copy_(selected)
        final=assess(model,valid)
        # The 64-update selection proxy must not make the final 256-update
        # held-out score worse than simply retaining the old bank.
        fitted=final
        kept=[]
        for j in range(len(cc)):
            accept=(final[j]['weighted_rmse']<=baseline[j]['weighted_rmse'] and
                    final[j]['fit_rmse']<=baseline[j]['fit_rmse']*1.01)
            kept.append(accept)
            if not accept:selected[j].copy_(model.reference[j]);beststep[j]=0
        with torch.no_grad():model.experts.copy_(selected)
        final,selected_pred=assess(model,valid,return_predictions=True)
        report=[dict(claim=k,train=len(by[k]['train']),valid=len(by[k]['valid']),baseline=baseline[j],selected=final[j],best_step=beststep[j]) for j,k in enumerate(cc)]
        for j,row in enumerate(report):row.update(fitted_before_gate=fitted[j],accepted=kept[j],changed=not torch.equal(selected[j],model.reference[j]))
        save(groupfile,dict(selected=selected.cpu(),reports=report,steps=steps,signature=signature));reports.extend(report);allm[cc]=selected
        # These values were already computed for selection. Retain them so
        # later error/coverage audits require no new teacher or GPU inference.
        save(folder/f'validation_{cc[0]:02d}.pt',dict(claims=cc,signature=signature,
            baseline=baseline_pred.cpu(),selected=selected_pred.cpu(),
            target=valid['target'].cpu(),posterior=valid['posterior'].cpu(),
            rows=[[dict(key=r['key'],history=r['source_history'],reach=r['reach'])
                   for r in by[k]['valid']] for k in cc]))
        del graph,model,train,valid,selected,baseline_pred,selected_pred;gc.collect();torch.cuda.empty_cache()
    save(folder/'model.pt',dict(experts=allm.cpu(),kind='game',trained_claims=claims,source='six2580 frontier teachers',fit=kind,edges=edges,updates=updates,steps=steps,original_only=original_only,signature=signature))
    atomic(folder/'report.json',dict(claims=reports,seconds=time.perf_counter()-began,steps=steps,signature=signature,
        changed_claims=[r['claim'] for r in reports if r['changed']],unobserved_claims='unchanged original matrices',initialization=kind,
        training_mix='untouched originals only' if original_only else 'approximately half untouched originals, half one-sided recombinations',
        caveat='Validation used for model selection; independent whole-policy evaluation remains necessary'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--edges',type=int,default=32768);p.add_argument('--updates',type=int,default=1024);p.add_argument('--steps',type=int,default=8000);p.add_argument('--kind',choices=['warm','fresh'],default='warm')
    p.add_argument('--claims',nargs='+',type=int);p.add_argument('--fit-tag',default='');p.add_argument('--original-only',action='store_true');a=p.parse_args();fit(a.edges,a.updates,a.steps,a.kind,a.claims,a.fit_tag,a.original_only)
