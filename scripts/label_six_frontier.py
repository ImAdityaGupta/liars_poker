"""Fresh, batched continuation-game search labels on immutable frontier inputs."""
import argparse,gc,time,json,hashlib
import torch
from scripts.pbs_six_frontier_study import OUT,SOURCE,save,atomic,event

def setup():
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    meta=json.loads((SOURCE/'manifest.json').read_text());env=torch.load(SOURCE/meta['environment']['file'],map_location='cuda',weights_only=True)
    d,t=env['d'],env['truth'];net=ContinuationGameBank(d,t,env['experts']);net.requires_grad_(False)
    torch.set_num_threads(4);return d,t,env['hand_counts'],net

def inputs(path=None):
    rows=torch.load(path or OUT/'inputs.pt',weights_only=False);unique={}
    for r in rows:
        key=hashlib.sha256(str(r['last']).encode()+r['x'].numpy().tobytes()+r['y'].numpy().tobytes()).hexdigest()
        if key in unique:
            assert unique[key]['family']==r['family'],'Cross-split duplicate PBS'
            continue
        unique[key]=dict(r,key=key)
    return list(unique.values())

@torch.no_grad()
def tree_for(last,rows,d,t,net,edges):
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_search import LargeChoiceSearch
    from scripts import pbs_large_search as module
    from scripts.pbs_continuation_game_engine import ContinuationGameEngine
    folder=OUT/f'teachers/e{edges}';path=folder/f'tree_{last:02d}.json'
    if path.exists():spec=json.loads(path.read_text())
    else:
        rr=[r for r in rows if r['last']==last and r['family']=='train'][:8]
        assert rr
        x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        prior=module.LargeChoiceEngine;module.LargeChoiceEngine=ContinuationGameEngine
        try:r=LargeChoiceSearch(d,t,net,updates=32,extra_edges=edges,passes=2,selection_updates=16,terminal_cutoff=10).solve((1<<last)|1,x,y)
        finally:module.LargeChoiceEngine=prior
        tr=r.e.tree;spec=dict(last=last,depth=tr.base_depth,extensions=list(tr.extensions),edges=tr.e,
            selection_inputs=[q['key'] for q in rr],claims=t.shape[-1])
        atomic(path,spec);r.e.close();del r,x,y;gc.collect();torch.cuda.empty_cache()
    return LargeTree(t.shape[-1],last,0,d.device,spec['depth'],spec['extensions'])

@torch.no_grad()
def inspect(e,x,y,reuse_workspace=True):
    p=e.average()
    # Reach construction may reuse the captured solver's scratch arrays. Only
    # this call sees updating=True; leaf and backup inspection stays read-only.
    updating=e.updating
    try:
        if reuse_workspace:e.updating=True
        reach=e.reaches(p,*e.entered(average=True))
    finally:e.updating=updating
    initial=e._workspace()[2];values=[];br=[]
    masses=[y@e.d.T,x@e.d];joint=(x*masses[0]).sum(1)
    for s in (0,1):
        for best in (False,True):
            if len(e.tree.boundary):e.leaves(reach,s,initial_values=initial,best_response=best)
            v,_=e.backup(p,reach,s,None,best_response=best,initial_values=initial,return_q=False)
            if best:br.append(v[:,0].clone())
            else:values.append(v[:,0].clone()/masses[s].clamp_min(1e-30))
    gap=sum((br[s]*(x,y)[s]).sum(1) for s in (0,1))/joint
    assert all(bool(torch.isfinite(z).all()) for z in values)
    return values,gap

@torch.no_grad()
def benchmark():
    from scripts.pbs_continuation_game_engine import ContinuationGameEngine
    rows=inputs();d,t,c,net=setup();last=min(set(r['last'] for r in rows),key=lambda q:abs(q-28))
    rr=[r for r in rows if r['last']==last and r['family']=='train'];results=[]
    for edges in (16384,32768,65536):
        tree=tree_for(last,rows,d,t,net,edges)
        for batch in (8,16,32,64,128):
            # Avoid an inevitable allocation failure based on preceding measured peak.
            previous=[v for v in results if v['edges_budget']==edges]
            if previous and previous[-1]['peak_gib']>12 and batch>previous[-1]['batch']:break
            part=[rr[i%len(rr)] for i in range(batch)];x=torch.stack([r['x'] for r in part]).to(d);y=torch.stack([r['y'] for r in part]).to(d)
            torch.cuda.reset_peak_memory_stats();e=ContinuationGameEngine(tree,d,t,batch,net=net,graph=True);tick=time.perf_counter();e.compile(x,y)
            e.advance(16);torch.cuda.synchronize();compile_s=time.perf_counter()-tick;tick=time.perf_counter();e.advance(128);torch.cuda.synchronize()
            seconds=time.perf_counter()-tick;values,gap=inspect(e,x,y)
            result=dict(last=last,edges_budget=edges,tree_edges=tree.e,batch=batch,seconds=seconds,seconds_per_label_512=seconds*4/batch,
                compile_seconds=compile_s,peak_gib=torch.cuda.max_memory_allocated()/2**30,gap=float(gap.mean()))
            results.append(result);atomic(OUT/'teacher_benchmark.json',results);event(stage='teacher_benchmark',**result)
            e.close();del e,x,y,values,gap;gc.collect();torch.cuda.empty_cache()
        del tree;gc.collect();torch.cuda.empty_cache()

@torch.no_grad()
def calibrate():
    from scripts.pbs_continuation_game_engine import ContinuationGameEngine
    rows=inputs();d,t,c,net=setup();report=[];claims=sorted({r['last'] for r in rows})
    for wish in (16,28,44,56):
        last=min(claims,key=lambda q:abs(q-wish))
        rr=[r for r in rows if r['last']==last and r['kind']=='original'][:8]
        x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        posterior=torch.cat((x*(y@d.T),y*(x@d)),1);posterior/=posterior.sum(1,keepdim=True)
        bank={}
        for edges in (16384,32768,65536):
            tree=tree_for(last,rows,d,t,net,edges);e=ContinuationGameEngine(tree,d,t,len(rr),net=net,graph=True);e.compile(x,y);tick=time.perf_counter();prior=0
            for updates in (512,1024):
                e.advance(updates-prior);prior=updates;v,gap=inspect(e,x,y);torch.cuda.synchronize()
                values=torch.cat(v,1);bank[(edges,updates)]=values
                save(OUT/f'calibration/c{last}_e{edges}_u{updates}.pt',dict(rows=rr,values=values.cpu(),gap=gap.cpu()))
                row=dict(last=last,edges=edges,updates=updates,seconds=time.perf_counter()-tick,gap=float(gap.mean()))
                report.append(row);event(stage='teacher_calibration',**row)
            e.close();del e,tree;gc.collect();torch.cuda.empty_cache()
        reference=bank[(65536,1024)]
        for r in report:
            if r['last']!=last:continue
            r['rmse_vs_largest']=float(((bank[(r['edges'],r['updates'])]-reference).square()*posterior).sum(1).mean().sqrt())
            if r['updates']==1024:r['iteration_drift']=float(((bank[(r['edges'],1024)]-bank[(r['edges'],512)]).square()*posterior).sum(1).mean().sqrt())
        atomic(OUT/'teacher_calibration.json',report)

@torch.no_grad()
def label(edges=32768,updates=1024,batch=32,limit=None,input_file=None,reuse=False,label_tag=''):
    from scripts.pbs_continuation_game_engine import ContinuationGameEngine
    assert not label_tag or label_tag.replace('_','').isalnum()
    rows=inputs(input_file);d,t,c,net=setup();folder=OUT/f'labels/e{edges}_u{updates}{"_"+label_tag if label_tag else ""}'
    save(folder/'inputs.pt',rows);completed=0;began=time.perf_counter()
    for last in sorted({r['last'] for r in rows}):
        if not any(r['last']==last and r['family']=='train' for r in rows):
            if not label_tag:continue
            assert (OUT/f'teachers/e{edges}/tree_{last:02d}.json').exists(),'Independent test must reuse the frozen training-selected tree'
        rr=[r for r in rows if r['last']==last]
        if limit is not None:rr=[r for fam in ('train','valid') for r in [q for q in rr if q['family']==fam][:limit]]
        todo=[r for r in rr if not (folder/'rows'/f"{r['key']}.pt").exists()]
        completed+=len(rr)-len(todo)
        if not todo:continue
        tree=tree_for(last,rows,d,t,net,edges)
        e=None
        for begin in range(0,len(todo),batch):
            part=todo[begin:begin+batch];x=torch.stack([r['x'] for r in part]).to(d);y=torch.stack([r['y'] for r in part]).to(d)
            tick=time.perf_counter()
            if e is None or e.batch!=len(part):
                if e is not None:e.close();del e;gc.collect();torch.cuda.empty_cache()
                e=ContinuationGameEngine(tree,d,t,len(part),net=net,graph=True);e.compile(x,y)
            else:e.configure(x,y)
            for it in range(0,updates,128):
                e.advance(min(128,updates-it))
                if it%256==0:event(stage='teacher_search',last=last,batch=len(part),edges=tree.e,update=it+min(128,updates-it),updates=updates)
            values,gap=inspect(e,x,y);torch.cuda.synchronize()
            for j,r in enumerate(part):save(folder/'rows'/f"{r['key']}.pt",dict(r,v0=values[0][j].cpu(),v1=values[1][j].cpu(),gap=float(gap[j]),edges=tree.e,updates=updates))
            completed+=len(part);event(stage='labels_saved',last=last,batch=len(part),completed=completed,
                batch_seconds=time.perf_counter()-tick,gap_mean=float(gap.mean()),total_seconds=time.perf_counter()-began)
            del x,y,values,gap
            if not reuse:e.close();del e;e=None;gc.collect();torch.cuda.empty_cache()
        if e is not None:e.close();del e;gc.collect();torch.cuda.empty_cache()
        del tree;gc.collect();torch.cuda.empty_cache()
    atomic(folder/'complete.json',dict(rows=completed,seconds=time.perf_counter()-began,edges=edges,updates=updates,limit=limit,input_file=str(input_file or OUT/'inputs.pt')))

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('task',choices=['benchmark','calibrate','label']);p.add_argument('--edges',type=int,default=32768);p.add_argument('--updates',type=int,default=1024);p.add_argument('--batch',type=int,default=32);p.add_argument('--limit',type=int);p.add_argument('--inputs',type=Path);p.add_argument('--reuse',action='store_true');p.add_argument('--label-tag',default='');a=p.parse_args()
    if a.task=='benchmark':benchmark()
    elif a.task=='calibrate':calibrate()
    else:label(a.edges,a.updates,a.batch,a.limit,a.inputs,a.reuse,a.label_tag)
