"""Broader independently solved ranges, with larger shared-tree GPU batches."""
import argparse
import time
import numpy as np
import torch
from scripts.run_pbs_context_research import OUT,LAB,setup,atomic,event,clean
from scripts.pbs_large_search import LargeChoiceSearch


@torch.no_grad()
def run(anchors=256,batch=24,updates=512):
    folder=OUT/'broader_data';folder.mkdir(exist_ok=True)
    d,t,c,net=setup();rng=np.random.default_rng(26112619)
    old=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    exclude={r['history'] for r in old}
    rows=torch.load(LAB/'matrix_refit_20261125/teacher_rows.pt',map_location='cpu',weights_only=False)
    candidates=[r for r in rows if r['history'] not in exclude]
    chosen=[]
    # Prioritize actual queried plies, rather than latest-claim number alone.
    for ply,share in [(4,.4),(5,.2),(6,.2),(3,.1),(7,.1)]:
        pool=[r for r in candidates if int(r['history']).bit_count()==ply]
        n=min(len(pool),round(anchors*share))
        chosen.extend(pool[i] for i in rng.choice(len(pool),n,replace=False))
    chosen=chosen[:anchors];inputs=[]
    for anchor,row in enumerate(chosen):
        gen=torch.Generator().manual_seed(26112619+anchor)
        tilt=c.cpu().float()@torch.randn(c.shape[1],generator=gen)
        tilt=(tilt-tilt.mean())/tilt.std().clamp_min(1e-5)
        for variant in range(4):
            x=row['x'].float().clone();y=row['y'].float().clone()
            if variant==1:x*=torch.exp(.7*tilt.clamp(-4,4))
            if variant==2:y*=torch.exp(-.7*tilt.clamp(-4,4))
            if variant==3:x=x.pow(.65);y=y.pow(.65)
            x/=x.sum();y/=y.sum()
            inputs.append(dict(history=row['history'],last=row['last'],actor=int(row['history']).bit_count()%2,
                x=x,y=y,ply=int(row['history']).bit_count(),anchor=anchor,variant=variant,teacher_reach=row.get('teacher_reach',1.)))
    recipe=dict(anchors=len(chosen),rows=len(inputs),batch=batch,updates=updates,extra_edges=16384,seed=26112619)
    if (folder/'recipe.json').exists():
        import json
        assert json.loads((folder/'recipe.json').read_text())==recipe
    atomic(folder/'recipe.json',recipe)
    groups={}
    for r in inputs:groups.setdefault((r['actor'],r['last']),[]).append(r)
    outputs=[];timings=[];start=time.perf_counter()
    for group,rr in sorted(groups.items()):
        for begin in range(0,len(rr),batch):
            cache=folder/f'batch_{group[0]}_{group[1]}_{begin}.pt'
            if cache.exists():
                saved=torch.load(cache,map_location='cpu',weights_only=False);outputs+=saved['rows'];timings.append(saved['metrics']);continue
            items=rr[begin:begin+batch];x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
            began=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            def progress(v):event(stage='broader_data',completed=len(outputs),requested=len(inputs),**v)
            q=LargeChoiceSearch(d,t,net,updates=updates,extra_edges=16384,passes=2,selection_updates=16,progress=progress).solve(items[0]['history'],x,y)
            mass=[y@d.T,x@d];joint=(x*mass[0]).sum(1)
            def values():return [q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
            v=values();gap=sum((q.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
            metrics=dict(actor=group[0],last=group[1],rows=len(items),edges=q.e.tree.e,updates=int(q.e.counter),
                gap_mean=float(gap.mean()),gap_max=float(gap.max()))
            # Continue selected teacher batches on the identical tree. Capture
            # the graph again and restore state; no accidental eager rollout.
            if len(timings)%12==0 or float(gap.max())>.005:
                e=q.e
                lists=('reg','sums','p','value_sum');singles=('choice_reg','choice_sum','gadget_reg','gadget_p','gadget_sum','counter')
                state={n:[z.clone() for z in getattr(e,n)] for n in lists}
                state.update({n:getattr(e,n).clone() for n in singles});e.prepare_graph(x,y)
                for n in lists:
                    for dst,src in zip(getattr(e,n),state[n]):dst.copy_(src)
                for n in singles:getattr(e,n).copy_(state[n])
                del state;e.advance(updates);p,reach,vv,br=e.inspect()
                new=[vv[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
                post=[x*mass[0]/joint[:,None],y*mass[1]/joint[:,None]]
                metrics['target_drift']=float(sum(((new[s]-v[s]).square()*post[s]).sum(1).mean() for s in (0,1))/2)**.5
                metrics['gap_after']=float((sum((br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint).max())
                metrics['updates']=int(e.counter);v=new
                del p,reach,vv,br,post
            result=[dict(r,v0=v[0][i].cpu().clone(),v1=v[1][i].cpu().clone(),
                target_kind='independent_broader_teacher',teacher_updates=metrics['updates']) for i,r in enumerate(items)]
            zero=(v[0]*x*mass[0]+v[1]*y*mass[1]).sum(1)/joint;assert float(zero.abs().max())<3e-5
            metrics.update(seconds=time.perf_counter()-began,peak_gib=torch.cuda.max_memory_allocated()/2**30)
            torch.save(dict(rows=result,metrics=metrics),cache);outputs+=result;timings.append(metrics)
            atomic(folder/'progress.json',dict(completed=len(outputs),requested=len(inputs),seconds=time.perf_counter()-start,batches=timings))
            event(stage='broader_batch_done',completed=len(outputs),requested=len(inputs),**metrics)
            del q,v,x,y;clean()
    torch.save(outputs,folder/'rows.pt');event(stage='broader_complete',rows=len(outputs),seconds=time.perf_counter()-start)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--anchors',type=int,default=256);p.add_argument('--batch',type=int,default=24);p.add_argument('--updates',type=int,default=512);a=p.parse_args()
    run(a.anchors,a.batch,a.updates)
