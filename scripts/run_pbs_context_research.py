"""Small, resumable GPU studies of richer PBS-conditioned continuation models."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import gc
import json
from pathlib import Path
import time
import traceback
from scripts.run_pbs_m_structure import ROOT,LAB,SOURCE,setup,atomic,read,sha,clean

OUT=LAB/'context_research_20261126'


def event(**v):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def dataset(d,extra_data=None):
    import torch
    from scripts.pbs_m_refit import MatrixData,validated_replay
    sources=[('expanded',LAB/'matrix_refit_20261125/teacher_rows.pt'),
             ('frontier',LAB/'matrix_refit_20261125/frontier_rows.pt')]
    data={};audit={}
    for name,path in sources:
        rr,aa=validated_replay(d,torch.load(path,map_location='cpu',weights_only=False))
        data[name]=MatrixData(d,rr);audit[name]=aa
    if (OUT/'range_rows.pt').exists():
        rr,aa=validated_replay(d,torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False))
        data['range_panel']=MatrixData(d,rr);audit['range_panel']=aa
    if extra_data:
        rr,aa=validated_replay(d,torch.load(extra_data,map_location='cpu',weights_only=False))
        data['fresh']=MatrixData(d,rr);audit['fresh']=aa
    atomic(OUT/'data_audit.json',audit)
    return data


def collect():
    import numpy as np
    import torch
    from scripts.pbs_large_search import LargeChoiceSearch
    d,t,c,net=setup()
    front=torch.load(LAB/'matrix_refit_20261125/frontier_rows.pt',map_location='cpu',weights_only=False)
    expanded=torch.load(LAB/'matrix_refit_20261125/teacher_rows.pt',map_location='cpu',weights_only=False)
    rng=np.random.default_rng(26112601)
    anchors=[]
    for source,rows in [('frontier',front),('odd_internal',[r for r in expanded if r['actor']==1])]:
        # Stratify latest-claim quartiles; preserve real histories/range supports.
        ordered=sorted(rows,key=lambda r:r['last'])
        for block in np.array_split(np.arange(len(ordered)),4):
            for j in rng.choice(block,min(8,len(block)),replace=False):
                row=dict(ordered[int(j)],anchor_source=source)
                row['actor']=int(row['history']).bit_count()%2
                anchors.append(row)
    inputs=[]
    for k,row in enumerate(anchors):
        gen=torch.Generator().manual_seed(261126+k)
        tilt=(c.cpu().float()@torch.randn(c.shape[1],generator=gen)).clamp(-4,4)
        tilt-=tilt.mean();tilt/=tilt.std().clamp_min(1e-5)
        for variant in range(4):
            x=row['x'].float().clone();y=row['y'].float().clone()
            if variant==1:x=x*torch.exp(.7*tilt)
            if variant==2:y=y*torch.exp(-.7*tilt)
            if variant==3:x=x.pow(.65);y=y.pow(.65)
            x/=x.sum();y/=y.sum()
            if float((x@d.cpu()*y).sum())<=0:continue
            inputs.append(dict(row,x=x,y=y,variant=variant,anchor=k))
    groups={}
    for r in inputs:groups.setdefault((r['actor'],r['last']),[]).append(r)
    outputs=[];batches=[];began=time.perf_counter()
    for (actor,last),group in sorted(groups.items()):
        for begin in range(0,len(group),8):
            cache=OUT/'range_batches'/f'a{actor}_c{last}_{begin}.pt'
            if cache.exists():
                v=torch.load(cache,map_location='cpu',weights_only=False)
                outputs+=v['rows'];batches.append(v['metrics']);continue
            rr=group[begin:begin+8];x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
            start=time.perf_counter()
            def progress(v):event(stage='range_teacher',completed=len(outputs),requested=len(inputs),**v)
            with torch.no_grad():
                q=LargeChoiceSearch(d,t,net,updates=1024,extra_edges=16384,passes=2,selection_updates=16,progress=progress).solve(rr[0]['history'],x,y)
                masses=(y@d.T,x@d);joint=(x*masses[0]).sum(1)
                v=[q.values[s][:,0]/masses[s].clamp_min(1e-30) for s in (0,1)]
                gap=sum((q.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
                zero=(v[0]*x*masses[0]+v[1]*y*masses[1]).sum(1)/joint
                assert float(zero.abs().max())<3e-5
                rows=[dict(r,v0=v[0][i].cpu().clone(),v1=v[1][i].cpu().clone(),local_gap=float(gap[i]),
                    target_kind='independent_pbs_solve_1024_16k',teacher_updates=1024) for i,r in enumerate(rr)]
                # Store a cheap decision-quality reference as well as value labels.
                leaves=q.e.leaves(q.reach,actor) if len(q.e.tree.boundary) else None
                _,action_values=q.e.backup(q.p,q.reach,actor,leaves)
                edge=torch.arange(int(q.e.tree.offsets[0]),int(q.e.tree.offsets[0]+q.e.tree.degrees[0]),device=d.device)
                columns=q.e.tree.column[edge].cpu();local=q.e.tree.local[edge]
                rq=action_values[:,local].transpose(1,2)/masses[actor][:,:,None].clamp_min(1e-30)
                rp=q.p[actor][:,local].transpose(1,2)
                for i,row in enumerate(rows):row.update(root_q=rq[i].cpu().clone(),root_policy=rp[i].cpu().clone(),root_columns=columns.clone())
                del leaves,action_values,rq,rp
                metrics=dict(actor=actor,last=last,rows=len(rr),edges=q.e.tree.e,
                    gap_mean=float(gap.mean()),gap_max=float(gap.max()),seconds=time.perf_counter()-start)
                # Continue the SAME final tree on selected batches to estimate target convergence.
                if len(batches)%8==0:
                    e=q.e
                    # solve() closes its graph before returning. Re-capture with
                    # a complete in-memory state restore, not a slow eager loop.
                    state={name:[z.clone() for z in getattr(e,name)] for name in ('reg','sums','p','value_sum')}
                    singles=('choice_reg','choice_sum','gadget_reg','gadget_p','gadget_sum','counter')
                    state.update({name:getattr(e,name).clone() for name in singles})
                    e.prepare_graph(x,y)
                    for name in ('reg','sums','p','value_sum'):
                        for dst,src in zip(getattr(e,name),state[name]):dst.copy_(src)
                    for name in singles:getattr(e,name).copy_(state[name])
                    del state
                    event(stage='teacher_convergence_probe',completed=len(outputs),last=last,updates=2048)
                    e.advance(1024);p,reach,vv,br=e.inspect()
                    newer=[vv[s][:,0]/masses[s].clamp_min(1e-30) for s in (0,1)]
                    post=[x*masses[0]/joint[:,None],y*masses[1]/joint[:,None]]
                    metrics['target_delta_1024_to_2048']=float(sum(((newer[s]-v[s]).square()*post[s]).sum(1).mean() for s in (0,1))/2)**.5
                    del p,reach,vv,br,newer,post
                cache.parent.mkdir(parents=True,exist_ok=True)
                torch.save(dict(rows=rows,metrics=metrics),cache);outputs+=rows;batches.append(metrics)
                torch.save(outputs,OUT/'range_rows.partial.pt')
                atomic(OUT/'collection.json',dict(completed=len(outputs),requested=len(inputs),batches=batches))
                event(stage='range_teacher_batch_done',completed=len(outputs),requested=len(inputs),**metrics)
                del q,v,x,y;clean()
    torch.save(outputs,OUT/'range_rows.pt')
    event(stage='range_teacher_complete',rows=len(outputs),seconds=time.perf_counter()-began)


def fit(steps=4000,tag='pilot',arms=None,range_focus=False,independent_only=False,extra_data=None,lr=.003,anchor_original=False,choice_temperature=0.):
    import torch
    from scripts.pbs_context_m import ContextM,continuation_parts,check_model,choice_gradient_prediction
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    from scripts.pbs_m_structure import StructuredM
    extra_data=Path(extra_data) if extra_data else None
    d,t,c,original=setup();data=dataset(d,extra_data);h=len(d)
    if independent_only:data={k:v for k,v in data.items() if k!='expanded'}
    base=(original.call_utility+original.correction).clamp(-1,1).detach()
    folder=OUT/tag;folder.mkdir(exist_ok=True)
    atomic(folder/'recipe.json',dict(steps=steps,range_focus=range_focus,independent_only=independent_only,
        extra_data=str(extra_data) if extra_data else None,extra_sha=sha(extra_data) if extra_data else None,lr=lr,anchor_original=anchor_original,choice_temperature=choice_temperature))
    def metrics(model):
        result={name:ds.metrics(model,ds.valid) for name,ds in data.items()}
        if 'range_panel' in data:
            ds=data['range_panel'];families={}
            for i in ds.valid.cpu().tolist():families.setdefault(ds.rows[i]['anchor'],{})[ds.rows[i]['variant']]=i
            pairs=[(v[0],v[k]) for v in families.values() if 0 in v for k in (1,2,3) if k in v]
            if pairs:
                aa,bb=zip(*pairs);ia=torch.tensor(aa,device=d.device);ib=torch.tensor(bb,device=d.device)
                def pred(ix):return model.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
                err=(pred(ib)-pred(ia))-(ds.target[ib]-ds.target[ia])
                w=(ds.posterior[ia]+ds.posterior[ib])*.5*(ds.support[ia]&ds.support[ib])
                w/=w.sum(1,keepdim=True).clamp_min(1e-30)
                result['range_panel']['sensitivity_rmse']=float((err.square()*w).sum(1).mean())**.5
                result['range_panel']['teacher_range_delta_rms']=float(((ds.target[ib]-ds.target[ia]).square()*w).sum(1).mean())**.5
        return result
    atomic(folder/'baseline.json',metrics(original))
    summary={}
    configurations=[('dense',False),('dense',True),('ranges',True),('global4',True),('row2',True)]
    if arms and 'potential_aux' in arms:configurations.append(('potential',True))
    for kind,aux in configurations:
        name=kind+('_aux' if aux else '')
        if arms and name not in arms:continue
        if (folder/f'{name}.json').exists():summary[name]=read(folder/f'{name}.json');continue
        torch.manual_seed(261126)
        if kind=='dense':
            model=ChoiceMatrixValue(d,t);model.correction.data.copy_(original.correction)
        elif kind=='ranges':model=StructuredM(d,t,c,base,'ranges').to(d.device)
        elif kind=='potential':
            from scripts.pbs_potential_m import PotentialM
            model=PotentialM(d,t,c,base).to(d.device)
        else:model=ContextM(d,t,base,kind).to(d.device)
        model.requires_grad_(True)
        if isinstance(model,ContextM):
            ds=data['frontier'];ix=ds.valid[:16]
            atomic(folder/f'{name}_checks.json',check_model(model,ds.x[ix],ds.y[ix],ds.last[ix],ds.actor[ix]))
        if kind=='potential':
            ds=data['frontier'];ix=ds.valid[:16]
            atomic(folder/f'{name}_checks.json',model.check(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix]))
        opt=torch.optim.Adam(model.parameters(),lr=lr)
        curves=[];best=None;began=time.perf_counter()
        for step in range(steps+1):
            if step in (0,250,1000,2000,4000,8000) or step==steps:
                with torch.no_grad():m=metrics(model)
                relevant=['frontier']+(['range_panel'] if 'range_panel' in m else [])
                selection=sum(m[k]['weighted_rmse'] for k in relevant)/len(relevant)
                row=dict(step=step,seconds=time.perf_counter()-began,metrics=m,selection=selection)
                curves.append(row);event(stage='fitting',arm=name,tag=tag,target=steps,**row)
                if best is None or selection<best['selection']:
                    best=row
                    torch.save(dict(kind=kind,aux=aux,state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                        source_sha=sha(SOURCE),step=step,metrics=m),folder/f'{name}.pt')
                atomic(folder/f'{name}_curve.json',curves)
            if step==steps:break
            parts=[]
            for group,ds in data.items():
                n=(96 if group=='range_panel' else 24) if range_focus else (32 if len(data)==3 else 48)
                ids=ds.train[torch.randint(len(ds.train),(n,),device=d.device)]
                parts.append([getattr(ds,k)[ids] for k in ('last','x','y','actor','target','weights','posterior')])
            last,x,y,actor,target,w,posterior=[torch.cat(v) for v in zip(*parts)]
            pred,qc,qm=choice_gradient_prediction(model,last,x,y,actor,choice_temperature)
            if step==0 and choice_temperature:
                with torch.no_grad():
                    reference=model.predict(last,x,y,actor)
                    torch.testing.assert_close(pred,reference,atol=0,rtol=0)
                    atomic(folder/f'{name}_surrogate_check.json',dict(identical_forward=True,temperature=choice_temperature))
            loss=(torch.nn.functional.smooth_l1_loss(pred,target,reduction='none')*w).sum(1).mean()
            extra=loss*0
            if aux:
                target_actor=torch.where(actor[:,None]==0,target[:,:h],target[:,h:])
                weight_actor=torch.where(actor[:,None]==0,w[:,:h],w[:,h:])*2
                valid=target_actor>qc+.02
                # Teacher value above CALL implies continuation must reach at least that value.
                # This supplies gradient even when hard max currently chooses CALL.
                miss=(target_actor-qm).clamp_min(0)
                extra=(torch.nn.functional.smooth_l1_loss(miss,torch.zeros_like(miss),reduction='none')*weight_actor*valid).sum(1).mean()
                loss=loss+.5*extra
            if range_focus:
                ds=data['range_panel']
                # Match belief-induced changes as well as absolute values.
                if step==0:
                    families={}
                    for i in ds.train.cpu().tolist():families.setdefault(ds.rows[i]['anchor'],{})[ds.rows[i]['variant']]=i
                    pairs=[(v[0],v[k]) for v in families.values() if 0 in v for k in (1,2,3) if k in v]
                    pair_ids=torch.tensor(pairs,device=d.device)
                pair=pair_ids[torch.randint(len(pair_ids),(16,),device=d.device)];ia,ib=pair.unbind(1)
                def prediction(ix):return model.predict(ds.last[ix],ds.x[ix],ds.y[ix],ds.actor[ix])
                delta=(prediction(ib)-prediction(ia))-(ds.target[ib]-ds.target[ia])
                pw=(ds.posterior[ia]+ds.posterior[ib])*.5*(ds.support[ia]&ds.support[ib]);pw/=pw.sum(1,keepdim=True).clamp_min(1e-30)
                loss=loss+(torch.nn.functional.smooth_l1_loss(delta,torch.zeros_like(delta),reduction='none')*pw).sum(1).mean()
            matrix=(model.call_utility+model.correction).clamp(-1,1) if kind=='dense' else model.matrices()
            call=model.call_utility if kind=='dense' else model.call_utility[:,None]
            anchor=(base if kind=='dense' else base[:,None]) if anchor_original else call
            loss=loss+.001*(matrix-anchor).square().mean()
            assert bool(torch.isfinite(loss)),name
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            with torch.no_grad():
                if kind=='dense':model.correction.copy_((model.call_utility+model.correction).clamp(-1,1)-model.call_utility)
                elif hasattr(model,'experts'):model.experts.clamp_(-1,1)
        summary[name]=dict(best=best,seconds=time.perf_counter()-began,steps=steps,curves=curves)
        atomic(folder/f'{name}.json',summary[name]);atomic(folder/'summary.json',summary)
        del model,opt;clean()
    event(stage='fit_complete',tag=tag,summary={k:dict(step=v['best']['step'],selection=v['best']['selection']) for k,v in summary.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['collect','fit']);p.add_argument('--steps',type=int,default=4000);p.add_argument('--tag',default='pilot')
    p.add_argument('--arms',nargs='+');p.add_argument('--range-focus',action='store_true');p.add_argument('--independent-only',action='store_true')
    p.add_argument('--extra-data');p.add_argument('--lr',type=float,default=.003);p.add_argument('--anchor-original',action='store_true');p.add_argument('--choice-temperature',type=float,default=0.);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    try:
        if a.task=='collect':collect()
        else:fit(a.steps,a.tag,a.arms,a.range_focus,a.independent_only,a.extra_data,a.lr,a.anchor_original,a.choice_temperature)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
