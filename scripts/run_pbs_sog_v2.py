"""Cold growing-resolver learning with distinct iterate-input supervision.

Production search/gadgets are unchanged. Independent ungadgeted teachers label
real PBS inputs; teacher batching, provenance and data coverage are explicit.
"""
import argparse,collections,gc,hashlib,json,os,sys,time,traceback,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts import run_pbs_sog as old
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_representation import make_model,compact_state
from scripts.pbs_sog import SOGSearch,SOGPolicy
from scripts.pbs_sog_v2_search import CapturingSearch
from scripts.pbs_sog_data import CandidatePool,capture_frontier,capture_anchors,band
from scripts.pbs_sog_evaluation import play
from scripts.pbs55_runtime import Opponent55
REPORT=Path('docs/experiments/showdown_rank6/2026-11-21_12-23-23_sog_cold_batched_learning.md')

def split_key(row):
    # Keep all CFR-iterate variants of a public history in the same split.
    return hashlib.sha256(str(row['history']).encode()).hexdigest()

def search_args(a):
    return dict(updates=a.updates,passes=a.passes,selection_updates=a.selection_updates,
        extra_edges=a.extra_edges,refresh=a.refresh,leaf_chunk=a.chunk,terminal_cutoff=a.terminal_cutoff)

class RecordingSearch(CapturingSearch):
    def __init__(self,a,d,t,net,pool,round_id):
        self.pool,self.round_id,self.a=pool,round_id,a
        super().__init__(d,t,net,**search_args(a),capture_points=a.capture_points,
            on_iterate=self.capture,progress=lambda v:old.log(stage='policy_search',round=round_id,**v))
    def capture(self,q,update):
        n=self.a.capture_rows*(2 if q.history==0 else 1)
        self.pool.add(capture_frontier(q,n,self.round_id,source='search_iterate',sample_id=update))
    def solve(self,*args,**kwargs):
        q=super().solve(*args,**kwargs)
        self.pool.add(capture_frontier(q,self.a.capture_rows*4,self.round_id,source='average_frontier'))
        self.pool.add(capture_anchors(q,self.round_id));return q

@torch.no_grad()
def validation_metrics(net,replay):
    result={}
    held=[r for r in replay if int(split_key(r)[:8],16)%10==0]
    for name,rows in [('all',held)]+[(v,[r for r in held if band(r)==v]) for v in ('early','middle','late')]:
        if not rows:continue
        errors=[];base_errors=[]
        for begin in range(0,len(rows),256):
            rr=rows[begin:begin+256];dev=net.deal.device
            x=torch.stack([r['x'] for r in rr]).to(dev);y=torch.stack([r['y'] for r in rr]).to(dev)
            last=torch.tensor([r['last'] for r in rr],device=dev);actor=torch.tensor([r['actor'] for r in rr],device=dev)
            target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in rr]).to(dev)
            pred=torch.cat(net.nonterminal(last,x,y,actor),1)
            baseline=torch.cat(net.call_values(last,x,y,actor),1)
            weights=torch.cat(net.marginals(x,y),1)/2
            errors.extend(((pred-target).square()*weights).sum(1).cpu().tolist())
            base_errors.extend(((baseline-target).square()*weights).sum(1).cpu().tolist())
        result[name]=dict(n=len(rows),weighted_rmse=float(np.mean(errors)**.5),baseline_weighted_rmse=float(np.mean(base_errors)**.5))
    return result

def main(a):
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);old.OUT=out;old.REPORT=out/'report.md' if a.smoke else REPORT
    if a.launch:
        import subprocess
        with (out/'training.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],
                cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)));return
    import fcntl
    lock=(out/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    old.atomic(out/'worker.json',dict(pid=os.getpid(),started=time.time()))
    config=vars(a).copy()
    for k in ('launch','rounds'):config.pop(k)
    paths=[Path(__file__),Path('scripts/pbs_sog_data.py'),Path('scripts/pbs_sog_v2_search.py'),
           Path('scripts/pbs_sog.py'),Path('scripts/pbs_sog_evaluation.py'),Path('scripts/pbs_representation.py'),Path('scripts/run_pbs_sog.py')]
    source={str(p.relative_to(ROOT) if p.is_absolute() else p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    receipt=out/'source_receipt.json'
    if receipt.exists():assert json.loads(receipt.read_text())==source,'Source changed; use a separate output directory'
    else:
        old.atomic(receipt,source);(out/'source').mkdir(exist_ok=True)
        for p in paths:shutil.copy2(p,out/'source'/p.name)
    d,t,c=setup();torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    checkpoint=out/'checkpoint.pt';state=torch.load(checkpoint,map_location='cpu',weights_only=False) if checkpoint.exists() else None
    if state:assert state['config']==config,'Recipe changed on resume'
    net=make_model(d,t,c,dict(kind='augmented_density',baseline='call',width=512),state['model'] if state else None).eval()
    optimizer=torch.optim.Adam(net.parameters(),lr=a.lr);rng=np.random.default_rng(a.seed)
    pool=CandidatePool(state['pending'] if state else [],capacity=a.pending_capacity)
    replay=state['replay'] if state else [];round_id=state['round'] if state else -1
    phase=state['phase'] if state else 'evaluate';games_done=state.get('games_done',0) if state else 0
    data=state.get('data',[]) if state else [];collection=state.get('collection',{}) if state else {};labelseconds=state.get('labelseconds',0.) if state else 0.
    if state:
        optimizer.load_state_dict(state['optimizer']);rng.bit_generator.state=state['rng']
        torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
    else:
        old.atomic(out/'recipe.json',config)
        digest=hashlib.sha256()
        for n,p in net.named_parameters():digest.update(n.encode());digest.update(p.detach().cpu().numpy().tobytes())
        old.atomic(out/'initial_network.json',dict(policy='fresh random hidden weights; zero learned residual; no historical replay',parameter_sha256=digest.hexdigest(),network_config=net.config()))
        old.report('Cold learning recipe:\n\n```json\n'+json.dumps(config,indent=2)+'\n```')
    del state
    last_save=0.
    def save(force=False):
        nonlocal last_save
        if not force and time.monotonic()-last_save<90:return
        old.save(checkpoint,dict(config=config,model=compact_state(net),optimizer=optimizer.state_dict(),round=round_id,phase=phase,
            replay=replay,pending=pool.snapshot(),data=data,games_done=games_done,collection=collection,labelseconds=labelseconds,
            rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        last_save=time.monotonic()
    def guard():
        if (out/'PAUSE').exists():save(True);raise InterruptedError('Paused with current labels and candidate queue saved')
        if shutil.disk_usage(out).free<2*2**30:save(True);raise InterruptedError('Disk guard: less than 2 GiB free; checkpoint saved')
    save(True);start_round=max(0,round_id)
    hybrid=None
    while a.rounds<0 or round_id<start_round+a.rounds:
        guard();a.active_round=round_id
        if phase=='evaluate':
            if round_id<0 or round_id%a.eval_every==0 or round_id%a.d1_every==0:
                if hybrid is None:hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
                s=SOGSearch(d,t,net,**search_args(a),progress=lambda v:old.log(stage='evaluation_opening',round=round_id,**v))
                uniform=d.new_full((1,len(d)),1/len(d))
                with torch.no_grad():opening=s.solve(0,uniform,uniform,updates=a.opening_updates)
                if round_id<0 or round_id%a.eval_every==0:old.evaluate(a,d,t,net,rng,round_id,hybrid,shared=(s,opening))
                if round_id<0 or round_id%a.d1_every==0:old.evaluate(a,d,t,net,rng,round_id,hybrid,'D1',shared=(s,opening))
                del opening,s;gc.collect();torch.cuda.empty_cache()
            round_id+=1;phase='collect';data=[];games_done=0;collection={'seconds':0.,'games':0};labelseconds=0.;save(True)
            if a.rounds>=0 and round_id>=start_round+a.rounds:break
        if phase=='collect':
            s=RecordingSearch(a,d,t,net,pool,round_id);uniform=d.new_full((1,len(d)),1/len(d));tic=time.perf_counter()
            with torch.no_grad():opening=s.solve(0,uniform,uniform,updates=a.opening_updates)
            policies=[SOGPolicy(s,i,opening) for i in (0,1)];del opening
            while games_done<a.games:
                guard()
                with torch.no_grad():play(d,t,policies,rng)
                games_done+=1;collection.update(games=games_done)
                old.log(stage='selfplay',round=round_id,game=games_done,games=a.games,queue=pool.describe(),seconds=time.perf_counter()-tic)
                save()
            collection['seconds']+=time.perf_counter()-tic
            del policies,s;gc.collect();torch.cuda.empty_cache();phase='labels';save(True)
        if phase=='labels':
            used=collections.Counter(band(r) for r in data);donekeys={r['key'] for r in data}
            terminal_used=sum(t.shape[-1]-r['last']-1<=a.terminal_cutoff for r in data)
            while len(data)<a.labels:
                guard()
                rows,terminal=pool.choose(batch=a.batch,min_batch=a.min_batch,remaining=a.labels-len(data),round_id=round_id,
                    used=used,terminal_used=terminal_used,terminal_cap=a.labels//5,k=t.shape[-1],terminal_cutoff=a.terminal_cutoff)
                if not rows:
                    old.log(stage='queue_wait_next_round',round=round_id,completed=len(data),queue=pool.describe());break
                # Early trees have substantially larger graph workspaces. The
                # real 5090 sweep reached OOM at 128; use measured safe caps.
                rows=rows[:min(a.batch,32 if rows[0]['last']<16 else 64)]
                last,actor=rows[0]['last'],rows[0]['actor'];updates=a.teacher_updates if last<40 else a.late_teacher_updates
                s=SOGSearch(d,t,net,**dict(search_args(a),updates=updates),progress=lambda v:old.log(stage='teacher_search',round=round_id,completed=len(data),requested=a.labels,**v))
                x=torch.stack([r['x'] for r in rows]).to(d.device);y=torch.stack([r['y'] for r in rows]).to(d.device);tic=time.perf_counter()
                with torch.no_grad():
                    q=s.solve(old.history_for(last,actor),x,y);targets=q.labels()
                    assert all(torch.isfinite(v).all() and v.abs().max()<=1.001 for v in targets),'Invalid teacher targets'
                    for i,row in enumerate(rows):
                        record=dict(row,v0=targets[0][i].cpu(),v1=targets[1][i].cpu(),round=round_id,teacher_updates=updates)
                        data.append(record);used[band(row)]+=1;donekeys.add(row['key'])
                    pool.commit(rows)
                    pool.add(capture_frontier(q,len(rows)*4,round_id,source='teacher_frontier',roots=rows),excluded=donekeys)
                elapsed=time.perf_counter()-tic;labelseconds+=elapsed;terminal_used+=len(rows) if terminal else 0
                old.log(stage='labels',round=round_id,completed=len(data),requested=a.labels,batch=len(rows),last=last,teacher_updates=updates,
                    batch_seconds=elapsed,seconds=labelseconds,ply_bands=dict(used),queue=pool.describe(),solve=q.metrics)
                del targets,q,s,x,y;gc.collect();torch.cuda.empty_cache();save()
            if len(data)<32:raise RuntimeError('Too few distinct eligible labels; inspect capture and batching')
            unique={r['key']:r for r in replay+data};replay=list(unique.values())[-a.replay:];phase='fit';save(True)
        if phase=='fit':
            guard();fit=old.fitting(a,net,[dict(r,key=split_key(r)) for r in replay],optimizer,round_id);fit['coverage']=validation_metrics(net,replay)
            old.save(out/f'policy_{round_id:04d}.pt',dict(round=round_id,model=compact_state(net),network_config=net.config(),config=config,source=source))
            old.log(stage='round_complete',round=round_id,new_labels=len(data),replay=len(replay),collection=collection,
                source_counts=dict(collections.Counter(r['source'] for r in data)),ply_bands=dict(collections.Counter(band(r) for r in data)),label_seconds=labelseconds,fit=fit)
            old.report(f"Round {round_id}: {len(data)} distinct new labels; {len(replay)} replay rows. Collection {collection['seconds']:.1f}s; teachers {labelseconds:.1f}s; fit {fit['seconds']:.1f}s.\n\n```json\n{json.dumps(fit,indent=2)}\n```")
            phase='evaluate';save(True)
    old.log(stage='complete',round=round_id)

def parser():
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--rounds',type=int,default=-1);p.add_argument('--out',default='artifacts/pbs_sog_cold_20261121')
    for name,value in [('updates',512),('opening-updates',4096),('teacher-updates',512),('late-teacher-updates',256),
        ('selection-updates',16),('passes',2),('extra-edges',4096),('refresh',1),('chunk',16384),('terminal-cutoff',10),
        ('games',32),('labels',4096),('batch',64),('min-batch',16),('capture-points',8),('capture-rows',64),
        ('pending-capacity',32768),('replay',65536),('fit-steps',2000),('fit-batch',512),
        ('eval-games',16),('eval-every',1),('d1-games',32),('d1-every',2),('seed',2026112103)]:
        p.add_argument('--'+name,type=int,default=value)
    p.add_argument('--lr',type=float,default=1e-4);return p
if __name__=='__main__':
    try:main(parser().parse_args())
    except InterruptedError as exc:old.log(stage='paused',reason=str(exc))
    except Exception:old.log(stage='failed',error=traceback.format_exc());raise
