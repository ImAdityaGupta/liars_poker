"""Measure inference inputs excluded by positive-joint-reach-only capture."""
import argparse,collections,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_sog_learning_lab import model,CallLeaf
from scripts.pbs_sog_v2_search import CapturingSearch
from scripts.pbs_sog_data import input_key
from scripts.pbs18_value_v2 import valid_range
from scripts.run_pbs_sog import atomic,save
OUT=Path('artifacts/pbs_sog_learning_lab_20261121')
def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());atomic(OUT/'coverage_status.json',v)
    with (OUT/'coverage_events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
@torch.no_grad()
def main(a):
    d,t,c=setup();pool={};broad_pool={};counter=[]
    for tag in a.models.split(','):
        if tag=='call':net=model(d,t,c,'small');leaf=CallLeaf(net)
        else:
            state=torch.load(OUT/f'{tag}.pt',map_location='cpu',weights_only=False);net=model(d,t,c,state['arch'],state=state['model']);leaf=net
        def capture(q,update):
            tr=q.e.tree;ii=tr.boundary;rx,ry=(r[:,ii].reshape(-1,len(d)) for r in q.reach)
            mass0=ry@d.T;mass1=rx@d;mass=(rx*mass0).sum(1)
            live=mass>0;cf=(mass0.sum(1)+mass1.sum(1))>0;excluded=cf&~live
            lasts=tr.lasts[ii].expand(len(q.e.x),-1).reshape(-1)
            # Diagnostic weight: total opponent counterfactual compatibility,
            # averaged over queried hand rows. This is not visitation frequency.
            weight=(mass0.sum(1)+mass1.sum(1))/len(d)
            row=dict(stage='capture',model=tag,update=update,frontier=len(mass),joint_live=int(live.sum()),
                cf_live=int(cf.sum()),excluded=int(excluded.sum()),
                excluded_cf_weight_share=float(weight[excluded].sum()/weight.sum().clamp_min(1e-30)),
                excluded_by_claim=dict(collections.Counter(lasts[excluded].cpu().tolist())))
            log(**row);counter.append(row)
            # Also retain a modest stratified sample of positive-reach inputs.
            # This distinguishes zero-reach omission from rare-claim coverage.
            for category,mask,quota in [('joint',live,2),('counterfactual',excluded,6)]:
                for last in lasts[mask].unique().tolist():
                    ids=torch.where(mask&(lasts==last))[0]
                    stride=max(1,len(ids)//quota);ids=ids[::stride][:quota]
                    xx,yy=valid_range(rx[ids]).cpu(),valid_range(ry[ids]).cpu()
                    for j,flat in enumerate(ids.cpu().tolist()):
                        node=int(ii[flat%len(ii)]);hist=q.history|(tr.masks[node]<<(tr.last+1))
                        r=dict(last=int(last),actor=int(tr.actors[node]),history=hist,ply=hist.bit_count(),x=xx[j].clone(),y=yy[j].clone(),
                            source=category+'_opening_query',generation=0,joint_reach=float(mass[flat]),origin=str(q.history),model=tag,capture_update=update)
                        r['key']=input_key(r);broad_pool[r['key']]=r
            # Sample actual normalized inference inputs, stratified by claim.
            for last in lasts[excluded].unique().tolist():
                ids=torch.where(excluded&(lasts==last))[0]
                if not len(ids):continue
                stride=max(1,len(ids)//6);ids=ids[::stride][:6]
                x,y=valid_range(rx[ids]).cpu(),valid_range(ry[ids]).cpu()
                for j,flat in enumerate(ids.cpu().tolist()):
                    node=int(ii[flat%len(ii)]);hist=q.history|(tr.masks[node]<<(tr.last+1))
                    r=dict(last=int(last),actor=int(tr.actors[node]),history=hist,ply=hist.bit_count(),x=x[j].clone(),y=y[j].clone(),
                        source='counterfactual_frontier',generation=0,joint_reach=0.,origin=str(q.history),model=tag,capture_update=update)
                    r['key']=input_key(r);pool[r['key']]=r
        search=CapturingSearch(d,t,leaf,updates=512,on_iterate=capture,capture_points=8)
        uniform=d.new_full((1,len(d)),1/len(d));tic=time.perf_counter()
        q=search.solve(0,uniform,uniform,updates=4096)
        log(stage='opening_complete',model=tag,seconds=time.perf_counter()-tic,unique_excluded_inputs=len(pool),solve=q.metrics)
        save(OUT/'counterfactual_candidates.pt',list(pool.values()))
        save(OUT/'query_coverage_candidates.pt',list(broad_pool.values()))
        del q,search,leaf,net;gc.collect();torch.cuda.empty_cache()
    log(stage='complete',inputs=len(pool),all_query_inputs=len(broad_pool))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',default='call,small_211101')
    try:main(p.parse_args())
    except Exception:log(stage='failed',error=traceback.format_exc());raise
