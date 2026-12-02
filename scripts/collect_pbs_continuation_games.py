"""Independent per-claim PBS teachers, split by empirical anchor history."""
import argparse
import hashlib
import time
import traceback
import numpy as np
import torch
from scripts.pbs_continuation_study import OUT,LAB,SOURCE,setup,read,atomic,save,sha,event,clean
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree

CLAIMS=list(range(3,68))

@torch.no_grad()
def root_inspection(e,x,y):
    """Only retain the required root vectors; reuse the solver value buffer."""
    p=e.average();reach=e.reaches(p,*e.entered(average=True));values=[];br=[]
    initial=e._workspace()[2]
    mass=[y@e.d.T,x@e.d];joint=(x*mass[0]).sum(1)
    for seat in (0,1):
        for best in (False,True):
            if len(e.tree.boundary):e.leaves(reach,seat,initial_values=initial,best_response=best and seat==e.tree.actor)
            v,_=e.backup(p,reach,seat,None,best_response=best,initial_values=initial,return_q=False)
            if best:br.append(v[:,0].clone())
            else:values.append(v[:,0].clone()/mass[seat].clamp_min(1e-30))
    gap=sum((br[s]*(x,y)[s]).sum(1) for s in (0,1))/joint
    return values,gap

def canonical(row):
    hist=int(row['history']);actor=int(row.get('actor',hist.bit_count()%2))
    x,y=[row[k].float().flatten().clone() for k in ('x','y')]
    if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()) or min(float(x.sum()),float(y.sum()))<=0:return None
    if actor:x,y=y,x
    x/=x.sum();y/=y.sum()
    return dict(x=x,y=y,source_history=hist,last=int(row['last']))

def prepare_inputs(c):
    manifest=OUT/'data/manifest.json'
    if manifest.exists():return read(manifest)
    source=[]
    for path in [LAB/'matrix_refit_20261125/teacher_rows.pt',LAB/'matrix_refit_20261125/frontier_rows.pt',
                 LAB/'context_research_20261126/broader_data/rows.pt']:
        source+=torch.load(path,map_location='cpu',weights_only=False)
    banks={}
    for r in source:
        if r.get('variant',0)!=0:continue
        q=canonical(r)
        if q is not None and q['last'] in CLAIMS:banks.setdefault(q['last'],{}).setdefault(q['source_history'],q)
    counts=c.cpu().float();result={}
    for claim in CLAIMS:
        bank=list(banks.get(claim,{}).values())
        bank.sort(key=lambda r:hashlib.sha256(f"split-{r['source_history']}".encode()).hexdigest())
        if not bank:
            h=len(c);bank=[dict(x=torch.full((h,),1/h),y=torch.full((h,),1/h),source_history=None,last=claim)]
        if len(bank)>=8:
            ntest=max(1,min(32,len(bank)//5));nval=max(1,len(bank)//5)
            test_bank=bank[:ntest];val_bank=bank[ntest:ntest+nval];train_bank=bank[ntest+nval:]
            split='disjoint train/validation/real-test public histories'
        elif len(bank)>=3:
            test_bank=bank[:1];val_bank=bank[1:2];train_bank=bank[2:];split='disjoint histories, sparse anchor bank'
        elif len(bank)==2:
            train_bank=bank[:1];val_bank=bank[1:];test_bank=[];split='one train/one validation history; no independent real test'
        else:
            train_bank=val_bank=bank;test_bank=[];split='single history or uniform fallback; independent perturbations only'
        inputs=[]
        for family,bb,n,offset in [('train',train_bank,512,0),('valid',val_bank,64,100000)]:
            rng=np.random.default_rng(2611262300+claim*1000000+offset)
            bx=torch.stack([r['x'] for r in bb]);by=torch.stack([r['y'] for r in bb])
            for i in range(n):
                vv=[]
                for b in (bx,by):
                    ids=rng.integers(len(b),size=4);w=torch.from_numpy(rng.dirichlet(np.ones(4))).float()
                    v=(b[ids]*w[:,None]).sum(0)
                    tilt=counts@torch.from_numpy(rng.normal(size=counts.shape[1])).float()
                    tilt=(tilt-tilt.mean())/tilt.std().clamp_min(1e-6)
                    v*=torch.exp(float(rng.uniform(0,.7))*tilt.clamp(-3,3));v=v.pow(float(rng.uniform(.7,1.3)));v/=v.sum()
                    vv.append(v)
                inputs.append(dict(x=vv[0],y=vv[1],actor=0,last=claim,history=(1<<claim)|1,family=family,index=i))
        for i,r in enumerate(test_bank):
            inputs.append(dict(r,actor=0,history=(1<<claim)|1,family='test',index=i))
        save(OUT/f'data/c{claim:02d}/inputs.pt',inputs)
        result[str(claim)]=dict(empirical_histories=len(banks.get(claim,{})),train_histories=len(train_bank),
             valid_histories=len(val_bank),test_histories=len(test_bank),split=split,
             train_source_histories=[r['source_history'] for r in train_bank],
             valid_source_histories=[r['source_history'] for r in val_bank],test_source_histories=[r['source_history'] for r in test_bank])
    payload=dict(source_sha=sha(SOURCE),claims=result,train=512,initial_train=128,valid=64,
        target='independently optimized average-profile values, no gadget',teacher_updates=512,teacher_extra_edges=16384,
        seed=2611262300,seat_convention='player to act canonicalized to P1 using symmetry')
    atomic(manifest,payload);event(stage='data_prepared',claims=len(result),sparse_claims=[k for k,v in result.items() if v['empirical_histories']<8])
    return payload

@torch.no_grad()
def tree_for(claim,d,t,net,inputs):
    path=OUT/f'data/c{claim:02d}/tree.json'
    if not path.exists():
        rr=[r for r in inputs if r['family']=='train'][:16]
        x=torch.stack([r['x'] for r in rr]).to(d);y=torch.stack([r['y'] for r in rr]).to(d)
        q=LargeChoiceSearch(d,t,net,updates=16,extra_edges=16384,passes=2,selection_updates=16).solve(rr[0]['history'],x,y)
        tr=q.e.tree
        spec=dict(claim=claim,depth=tr.base_depth,extensions=list(tr.extensions),edges=tr.e)
        atomic(path,spec);del q;clean()
    spec=read(path)
    return LargeTree(t.shape[-1],claim,0,d.device,spec['depth'],spec['extensions'])

@torch.no_grad()
def benchmark():
    d,t,c,net=setup();prepare_inputs(c);results=[]
    for claim in (8,26,48):
        inputs=torch.load(OUT/f'data/c{claim:02d}/inputs.pt',map_location='cpu',weights_only=False)
        tree=tree_for(claim,d,t,net,inputs)
        for batch in (16,32,48,64,96,128):
            x=torch.stack([r['x'] for r in inputs[:batch]]).to(d);y=torch.stack([r['y'] for r in inputs[:batch]]).to(d)
            if tree.e*batch>2_200_000:
                results.append(dict(claim=claim,batch=batch,skipped='projected state exceeds tested opening memory budget'));continue
            torch.cuda.reset_peak_memory_stats();e=None;began=time.perf_counter()
            try:
                e=LargeChoiceEngine(tree,d,t,batch,net=net,graph=True);e.compile(x,y);e.advance(8)
                torch.cuda.synchronize();compile_s=time.perf_counter()-began;start=time.perf_counter();e.advance(64);torch.cuda.synchronize()
                s=(time.perf_counter()-start)/64;start=time.perf_counter();v,br=root_inspection(e,x,y);torch.cuda.synchronize();inspection=time.perf_counter()-start
                row=dict(claim=claim,batch=batch,edges=tree.e,seconds_per_update=s,compile_seconds=compile_s,inspect_seconds=inspection,
                         estimated_seconds_per_label=(compile_s+512*s+inspection)/batch,peak_gib=torch.cuda.max_memory_allocated()/2**30)
                del v,br
            except torch.OutOfMemoryError:
                row=dict(claim=claim,batch=batch,oom=True)
            finally:
                if e is not None:e.close()
                del e,x,y;clean()
            results.append(row);atomic(OUT/'teacher_benchmark.json',dict(results=results));event(stage='teacher_benchmark',**row)
        del tree;clean()

def batch_for(claim):
    rows=[r for r in read(OUT/'teacher_benchmark.json').get('results',[]) if 'estimated_seconds_per_label' in r and r['peak_gib']<28]
    if not rows:return 32
    nearest=min({r['claim'] for r in rows},key=lambda k:abs(k-claim))
    return min((r for r in rows if r['claim']==nearest),key=lambda r:r['estimated_seconds_per_label'])['batch']

@torch.no_grad()
def collect(train_count,only_claim=None):
    d,t,c,net=setup();manifest=prepare_inputs(c);all_claims=CLAIMS if only_claim is None else [only_claim]
    start=time.perf_counter();completed=0;requested=sum(train_count+64+manifest['claims'][str(k)]['test_histories'] for k in all_claims)
    for claim in all_claims:
        folder=OUT/f'data/c{claim:02d}';inputs=torch.load(folder/'inputs.pt',map_location='cpu',weights_only=False)
        tree=tree_for(claim,d,t,net,inputs);batch=batch_for(claim)
        while batch*tree.e>2_200_000:batch//=2
        for family in ('train','valid','test'):
            rr=[r for r in inputs if r['family']==family and (family!='train' or r['index']<train_count)]
            # Per-row files make batch tuning/restart independent of chunk size.
            missing=[r for r in rr if not (folder/f"labels/{family}_{r['index']:04d}.pt").exists()]
            completed+=len(rr)-len(missing)
            for begin in range(0,len(missing),batch):
                items=missing[begin:begin+batch];x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
                began=time.perf_counter();e=LargeChoiceEngine(tree,d,t,len(items),net=net,graph=True);e.compile(x,y)
                for _ in range(4):
                    e.advance(128);event(stage='teacher',claim=claim,family=family,completed=completed,requested=requested,
                        update=int(e.counter),updates=512,batch=len(items),edges=tree.e,elapsed_seconds=time.perf_counter()-start)
                values,gap=root_inspection(e,x,y);mass=[y@d.T,x@d];joint=(x*mass[0]).sum(1)
                zero=sum((values[s]*(x,y)[s]*mass[s]).sum(1) for s in (0,1))/joint
                assert float(zero.abs().max())<3e-5 and all(bool(torch.isfinite(vv).all()) for vv in values)
                for i,r in enumerate(items):save(folder/f"labels/{family}_{r['index']:04d}.pt",dict(r,v0=values[0][i].cpu(),v1=values[1][i].cpu(),teacher_updates=512,local_gap=float(gap[i])))
                metrics=dict(claim=claim,family=family,batch=len(items),edges=tree.e,gap_mean=float(gap.mean()),seconds=time.perf_counter()-began)
                if family=='train' and items[0]['index']==0 and claim in (3,8,18,26,38,48,58,67):
                    e.advance(512);vv,gg=root_inspection(e,x,y)
                    delta=[vv[s]-values[s] for s in (0,1)]
                    metrics['drift_512_1024']=float(sum((delta[s].square()*(x,y)[s]*mass[s]/joint[:,None]).sum(1).mean() for s in (0,1))/2)**.5
                    metrics['gap_1024_mean']=float(gg.mean())
                    atomic(folder/'stability.json',metrics);del vv,gg,delta
                completed+=len(items);atomic(OUT/'collection.json',dict(completed=completed,requested=requested,train_per_claim=train_count,
                     elapsed_seconds=time.perf_counter()-start,last_batch=metrics));event(stage='teacher_batch_done',completed=completed,requested=requested,**metrics)
                e.close();del e,values,x,y;clean()
        del tree;clean()
    atomic(OUT/f'collected_{train_count}.json',dict(complete=True,claims=all_claims,positions=requested,seconds=time.perf_counter()-start))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--benchmark',action='store_true');p.add_argument('--train',type=int,default=128);p.add_argument('--claim',type=int);a=p.parse_args()
    try:
        if a.benchmark:benchmark()
        else:collect(a.train,a.claim)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
