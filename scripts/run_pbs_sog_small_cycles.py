"""Finite learning cycles after the laboratory's cold fits; no indefinite launch.

Actual inference queries, including counterfactual-only branches, supply the
next teacher inputs. Evaluation opponents never supply training data. Every
cycle freezes its teacher, fits a student, and measures fresh actual-policy D1.
"""
import argparse,collections,gc,json,os,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from types import SimpleNamespace
from scripts.benchmark_pbs_block_d1 import setup
from scripts import run_pbs_sog as old
from scripts.pbs_sog import SOGSearch,SOGPolicy
from scripts.pbs_sog_v2_search import CapturingSearch
from scripts.pbs_sog_learning_lab import model,FitData,FloorFitData,fit,save_model,diverse_rows,ActorFloorLeaf
from scripts.screen_pbs_sog_raw_loss import fit_raw
from scripts.pbs_sog_data import input_key,capture_anchors
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs_sog_evaluation import play
from scripts.pbs55_runtime import Opponent55
LAB=Path('artifacts/pbs_sog_learning_lab_20261121')

@torch.no_grad()
def sample_queries(q,count,seed):
    e=q.e;ii=e.tree.boundary
    if not len(ii):return []
    rx,ry=(v[:,ii].reshape(-1,len(e.d)) for v in q.reach)
    m0,m1=ry@e.d.T,rx@e.d;joint=(rx*m0).sum(1);cf=(m0.sum(1)+m1.sum(1))/len(e.d)
    ids=torch.where(cf>0)[0]
    if not len(ids):return []
    j=joint[ids];j=j/j.sum() if j.sum()>0 else torch.ones_like(j)/len(j)
    prob=.4*j+.4*cf[ids]/cf[ids].sum()+.2/len(ids)
    g=torch.Generator(device=e.d.device);g.manual_seed(seed%(2**63-1))
    chosen=ids[torch.multinomial(prob,min(count,len(ids)),replacement=False,generator=g)]
    x,y=valid_range(rx[chosen]).cpu(),valid_range(ry[chosen]).cpu();rows=[]
    boundary=ii.cpu().tolist();lasts=e.tree.lasts[ii].cpu().tolist();actors=e.tree.actors[ii].cpu().tolist()
    joint_values=joint[chosen].cpu().tolist()
    for i,flat in enumerate(chosen.cpu().tolist()):
        offset=flat%len(ii);node=boundary[offset];history=q.history|(e.tree.masks[node]<<(e.tree.last+1))
        r=dict(last=lasts[offset],actor=actors[offset],history=history,ply=history.bit_count(),x=x[i].clone(),y=y[i].clone(),
            source='cf_query' if joint_values[i]==0 else 'joint_query',joint_reach=joint_values[i],generation=0)
        r['key']=input_key(r);rows.append(r)
    return rows

class RecordingSearch(CapturingSearch):
    def __init__(self,d,t,net,pool,cycle,updates=512):
        self.pool,self.cycle=pool,cycle
        super().__init__(d,t,net,updates=updates,capture_points=8,on_iterate=self.capture)
    def capture(self,q,update):
        rows=sample_queries(q,128 if q.history==0 else 64,371+7919*update+self.cycle*1000003+q.history)
        self.pool.update((r['key'],r) for r in rows)
    def solve(self,*args,**kw):
        q=super().solve(*args,**kw);self.capture(q,0)
        self.pool.update((r['key'],r) for r in capture_anchors(q,self.cycle));return q

def main(a):
    out=LAB/a.tag;out.mkdir(exist_ok=True);old.OUT=out;old.REPORT=out/'report.md'
    if a.launch:
        import subprocess
        with (out/'worker.log').open('a') as f:p=subprocess.Popen([sys.executable,'-u',__file__,*[x for x in sys.argv[1:] if x!='--launch']],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(p.pid);return
    assert not (out/'checkpoint.pt').exists(),'Finite pilot already has a checkpoint; inspect before rerunning'
    d,t,c=setup();initial=torch.load(LAB/f'{a.initial}.pt',map_location='cpu',weights_only=False)
    net=model(d,t,c,initial['arch'],state=initial['model']);optimizer=torch.optim.Adam(net.parameters(),lr=1e-4)
    replay=[]
    for name in ('labels.pt','expanded_labels.pt','query_coverage_labels.pt'):
        replay.extend(torch.load(LAB/name,map_location='cpu',weights_only=False))
    original_keys={r['key'] for r in replay[:1024]}
    old.atomic(out/'recipe.json',vars(a));hybrid=None
    for cycle in range(a.cycles):
        pool={};rng=np.random.default_rng(a.seed+cycle*100000);start=time.perf_counter()
        leaf=ActorFloorLeaf(net) if a.call_floor else net
        search=RecordingSearch(d,t,leaf,pool,cycle,a.updates);uniform=d.new_full((1,len(d)),1/len(d))
        with torch.no_grad():opening=search.solve(0,uniform,uniform,updates=a.opening_updates)
        players=[SOGPolicy(search,s,opening) for s in (0,1)]
        for game in range(a.games):
            with torch.no_grad():play(d,t,players,rng)
            old.log(stage='collect',cycle=cycle,game=game+1,games=a.games,queries=len(pool),seconds=time.perf_counter()-start)
        del players,search,opening;gc.collect();torch.cuda.empty_cache()
        rows=diverse_rows(list(pool.values()),min(a.labels,len(pool)),seed=100+cycle)
        old.save(out/f'queries_{cycle:02d}.pt',list(pool.values()))
        groups=collections.defaultdict(list)
        for r in rows:groups[r['last'],r['actor']].append(r)
        data=[];label_start=time.perf_counter()
        for key,rr in sorted(groups.items(),key=lambda item:-len(item[1])):
            for begin in range(0,len(rr),32):
                bb=rr[begin:begin+32];x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
                budget=a.teacher_updates if key[0]<40 else max(1,a.teacher_updates//2)
                with torch.no_grad():
                    q=SOGSearch(d,t,leaf,updates=budget).solve(old.history_for(*key),x,y);target=q.labels()
                    assert all(torch.isfinite(v).all() and v.abs().max()<=1.001 for v in target)
                    for i,r in enumerate(bb):data.append(dict(r,v0=target[0][i].cpu(),v1=target[1][i].cpu(),teacher_updates=budget))
                old.save(out/f'labels_{cycle:02d}.pt',data)
                old.log(stage='labels',cycle=cycle,completed=len(data),requested=len(rows),last=key[0],batch=len(bb),local_gap=q.metrics['entered_leaf_game_gap_mean'],seconds=time.perf_counter()-label_start)
                del q,target,x,y;gc.collect();torch.cuda.empty_cache()
        old_keys={r['key'] for r in replay}
        old.log(stage='data_composition',cycle=cycle,queries=len(pool),labels=len(data),
            sources=dict(collections.Counter(r['source'] for r in data)),
            plies=dict(collections.Counter(r['ply'] for r in data)),
            distinct_histories=len({r['history'] for r in data}),
            relabelled_existing_inputs=sum(r['key'] in old_keys for r in data),
            label_seconds=time.perf_counter()-label_start)
        replay=list({r['key']:r for r in replay+data}.values())
        cache=(FloorFitData if a.call_floor else FitData)(net,replay);new_keys={r['key'] for r in data}
        fresh=cache.valid[torch.tensor([replay[i]['key'] in new_keys for i in cache.valid.cpu().tolist()],device=d.device)]
        original=cache.valid[torch.tensor([replay[i]['key'] in original_keys for i in cache.valid.cpu().tolist()],device=d.device)]
        def event(**v):old.log(cycle=cycle,fresh_valid=cache.metrics(net,fresh) if len(fresh) else None,original_valid=cache.metrics(net,original),**v)
        optimizer=(fit_raw(net,cache,a.fit_steps,log=event,optimizer=optimizer) if a.loss=='raw' else fit(net,cache,a.fit_steps,log=event,optimizer=optimizer)[0])
        save_model(out/f'policy_{cycle:02d}.pt',net,initial['arch'],cycle=cycle,call_floor=a.call_floor,valid=cache.metrics(net))
        old.save(out/'checkpoint.pt',dict(model={k:v.detach().cpu() for k,v in net.named_parameters()},optimizer=optimizer.state_dict(),replay=replay,cycle=cycle,config=vars(a)))
        old.log(stage='cycle_complete',cycle=cycle,new_labels=len(data),replay=len(replay),seconds=time.perf_counter()-start)
        del cache;gc.collect();torch.cuda.empty_cache()
        if hybrid is None:hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
        search=SOGSearch(d,t,leaf,updates=a.updates)
        with torch.no_grad():opening=search.solve(0,uniform,uniform,updates=a.opening_updates)
        # The same public trajectory seeds as the frozen laboratory panels.
        evaluation_args=SimpleNamespace(**(vars(a)|{'seed':a.seed-(cycle+1)*100000}))
        old.evaluate(evaluation_args,d,t,net,rng,cycle,hybrid,'D1',shared=(search,opening))
        del search,opening;gc.collect();torch.cuda.empty_cache()
        if (out/'STOP_AFTER_CYCLE').exists():
            old.log(stage='complete',cycle=cycle,reason='Requested review boundary reached; all labels, fit and evaluation retained')
            return
    old.log(stage='complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--initial',required=True);p.add_argument('--tag',required=True);p.add_argument('--launch',action='store_true')
    p.add_argument('--cycles',type=int,default=2);p.add_argument('--games',type=int,default=6);p.add_argument('--labels',type=int,default=1024)
    p.add_argument('--loss',choices=['raw','bounded'],default='bounded');p.add_argument('--seed',type=int,default=2026112103)
    p.add_argument('--d1-games',type=int,default=32);p.add_argument('--eval-games',type=int,default=16)
    p.add_argument('--opening-updates',type=int,default=4096);p.add_argument('--updates',type=int,default=512)
    p.add_argument('--teacher-updates',type=int,default=256);p.add_argument('--fit-steps',type=int,default=8000)
    p.add_argument('--call-floor',action='store_true')
    try:main(p.parse_args())
    except Exception:old.log(stage='failed',error=traceback.format_exc());raise
