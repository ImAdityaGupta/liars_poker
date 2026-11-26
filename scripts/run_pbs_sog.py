"""Resumable SoG-inspired self-play / recursive-query learning.

No training against hybrid or A011. Those opponents are loaded only for
evaluation. All value targets come from ungadgeted PBS solves; gadget-root
values are deliberately excluded from the value-network dataset.
"""
import argparse,collections,gc,hashlib,json,os,sys,time,traceback,shutil
from pathlib import Path
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs_matrix_extension import prepare_legacy,make_agent
from scripts.pbs_sog import SOGSearch,SOGPolicy
from scripts.pbs_sog_evaluation import play,ActualD1
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls

OUT=Path('artifacts/pbs_sog_20261120')
REPORT=Path('docs/experiments/showdown_rank6/2026-11-20_23-40-00_sog_growing_resolver.md')

def atomic(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)

def log(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)

def save(path,value):
    temp=path.with_suffix(path.suffix+'.tmp');torch.save(value,temp);temp.replace(path)

def report(text):
    with REPORT.open('a',encoding='utf8') as f:f.write('\n\n### '+time.strftime('%Y-%m-%d %H:%M UTC',time.gmtime())+'\n\n'+text+'\n')

def stats(v):
    v=np.asarray(v);m=float(v.mean());se=float(v.std(ddof=1)/len(v)**.5) if len(v)>1 else None
    return dict(n=len(v),win_percent=100*m,ci95=None if se is None else [100*(m-1.96*se),100*(m+1.96*se)])

def history_for(last,actor):
    if last<0:return 0
    if actor==1:return 1<<last
    if last==0:raise ValueError('Impossible even history ending at claim zero')
    return (1<<last)|1

def load_net(d,t,c):
    prepare_legacy();agent=make_agent('A011',d,t,c,{'H152':'artifacts/reference_hybrid152k/average_policy'})
    net=agent.search.net.eval();net.requires_grad_(True)
    return net

def search_for(a,d,t,net,teacher=False):
    return SOGSearch(d,t,net,updates=a.teacher_updates if teacher else a.updates,
        selection_updates=a.selection_updates,passes=a.passes,extra_edges=a.extra_edges,
        refresh=a.refresh,leaf_chunk=a.chunk,terminal_cutoff=a.terminal_cutoff,
        progress=lambda v:log(stage='teacher_search' if teacher else 'policy_search',
            round=getattr(a,'active_round',None),**v))

@torch.no_grad()
def collect(a,d,t,net,pending,rng,round_id):
    a.active_round=round_id
    s=search_for(a,d,t,net);x=d.new_ones(1,len(d))/len(d);start=time.perf_counter()
    opening=s.solve(0,x,x,updates=a.opening_updates)
    pending.extend(opening.root_query()+opening.queries(32));policies=[SOGPolicy(s,i,opening,on_query=pending.extend) for i in (0,1)]
    log(stage='selfplay_opening',round=round_id,**opening.metrics);del opening;gc.collect()
    scores=[]
    for i in range(a.games):
        if (OUT/'PAUSE').exists():raise InterruptedError('PAUSE requested')
        score=play(d,t,policies,rng);scores.append(score['score'])
        entries=[b.metrics['guard_entry_mean'] for p in policies for b in p.blocks.values()
                 if 'guard_entry_mean' in b.metrics]
        log(stage='selfplay',round=round_id,game=i+1,games=a.games,queries=len(pending),
            seconds=time.perf_counter()-start,solves=sum(p.solves for p in policies),
            cached_guard_entry_mean=float(np.mean(entries)) if entries else None)
    del policies;gc.collect();torch.cuda.empty_cache()
    return dict(seconds=time.perf_counter()-start,games=a.games,mean_p1=float(np.mean(scores)))

@torch.no_grad()
def labels(a,d,t,net,pending,rng,round_id):
    a.active_round=round_id
    start=time.perf_counter();s=search_for(a,d,t,net,teacher=True);out=[];recursive=[]
    # Group same public suffix and actor. Inputs are full belief factors.
    # Selecting buckets proportional to occupancy retains their query frequency.
    pool=list(pending);rng.shuffle(pool)
    ordinary=[r for r in pool if r.get('source')=='visited_anchor']
    frontier=[r for r in pool if r.get('source')!='visited_anchor']
    # Do not repeat scarce mainline inputs to pretend to create more data.
    take=min(len(ordinary),a.labels//2)
    pool=ordinary[:take]+frontier[:a.labels-take]
    groups=collections.defaultdict(list)
    for row in pool:groups[row['last'],row['actor']].append(row)
    for (last,actor),rows in sorted(groups.items()):
        for begin in range(0,len(rows),a.batch):
            batch=rows[begin:begin+a.batch]
            x=torch.cat([r['x'] for r in batch]).to(d.device);y=torch.cat([r['y'] for r in batch]).to(d.device)
            solution=s.solve(history_for(last,actor),x,y)
            target=solution.labels()
            if not all(bool(torch.isfinite(v).all()) for v in target):raise FloatingPointError('Non-finite teacher target')
            if max(float(v.abs().max()) for v in target)>1.001:raise FloatingPointError('Teacher value outside utility bounds')
            for i,r in enumerate(batch):
                key=hashlib.sha256(str((last,actor)).encode()+r['x'].numpy().tobytes()+r['y'].numpy().tobytes()).hexdigest()
                out.append(dict(last=last,actor=actor,x=r['x'][0],y=r['y'][0],
                    v0=target[0][i].cpu(),v1=target[1][i].cpu(),key=key,
                    round=round_id,teacher_updates=a.teacher_updates,source=r.get('source','recursive')))
            recursive.extend(solution.queries(max(2,len(batch))))
            log(stage='labels',round=round_id,completed=len(out),requested=len(pool),batch=len(batch),
                last=last,seconds=time.perf_counter()-start,solve=solution.metrics)
            del solution;gc.collect();torch.cuda.empty_cache()
    # Bounded recursive queue; ordinary-query quota is filled only if available.
    retained=pool[-a.labels//2:];pending.clear();pending.extend(retained+recursive[-a.labels:])
    return out,time.perf_counter()-start

def fitting(a,net,replay,optimizer,round_id):
    # Features/baselines are independent of weights. Construct once per fitting
    # phase; GPU minibatches never rebuild compatibility or call payoff tensors.
    device=net.deal.device;start=time.perf_counter()
    x=torch.stack([r['x'] for r in replay]).to(device);y=torch.stack([r['y'] for r in replay]).to(device)
    last=torch.tensor([r['last'] for r in replay],device=device);actor=torch.tensor([r['actor'] for r in replay],device=device)
    target=torch.stack([torch.cat((r['v0'],r['v1'])) for r in replay]).to(device)
    hold=torch.tensor([int(r['key'][:8],16)%10==0 for r in replay],device=device)
    train=torch.where(~hold)[0];valid=torch.where(hold)[0]
    if not len(train) or not len(valid):raise ValueError('Need independent hash-held-out PBS groups')
    with torch.no_grad():
        feats=[]
        for begin in range(0,len(x),256):
            sl=slice(begin,begin+256);feats.append(net.features(last[sl],x[sl],y[sl],actor[sl])[0])
        f=torch.cat(feats);m0,m1=net.marginals(x,y)
        weights=.5/len(net.deal)+.5*torch.cat((m0,m1),1)
    def predict(ix):
        swap=torch.zeros(len(ix),1,dtype=torch.bool,device=device)
        return torch.cat(net.from_features(f[ix],x[ix],y[ix],swap),1)
    @torch.no_grad()
    def error(ix):
        total=0.;count=0
        for ids in ix.split(1024):total+=float((predict(ids)-target[ids]).square().sum());count+=len(ids)*target.shape[1]
        return (total/max(1,count))**.5
    before=error(valid);net.train()
    for step in range(a.fit_steps):
        ids=train[torch.randint(len(train),(min(a.fit_batch,len(train)),),device=device)]
        pred=predict(ids);loss=(torch.nn.functional.smooth_l1_loss(pred,target[ids],reduction='none')*weights[ids]).sum(1).mean()/2
        if not bool(torch.isfinite(loss)):raise FloatingPointError('Non-finite fitting loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
        if step%250==0:log(stage='fit',round=round_id,step=step,steps=a.fit_steps,loss=float(loss),heldout_before=before)
    net.eval();after=error(valid);trainerr=error(train)
    result=dict(seconds=time.perf_counter()-start,heldout_before=before,heldout_after=after,
                train_rmse=trainerr,train_rows=len(train),heldout_rows=len(valid))
    log(stage='fit_complete',round=round_id,**result);return result

@torch.no_grad()
def evaluate(a,d,t,net,rng,round_id,hybrid,opponent='H152',shared=None):
    a.active_round=round_id
    completed=[]
    if (OUT/'evaluations.jsonl').exists():
        completed=[json.loads(line) for line in (OUT/'evaluations.jsonl').read_text().splitlines() if line]
    for row in completed:
        if row['round']==round_id and row['opponent']==opponent:return row
    start=time.perf_counter()
    if shared is None:
        s=search_for(a,d,t,net);x=d.new_ones(1,len(d))/len(d)
        opening=s.solve(0,x,x,updates=a.opening_updates)
    else:s,opening=shared
    results={}
    for seat in (0,1):
        policy=SOGPolicy(s,seat,opening);other=ActualD1(policy) if opponent=='D1' else hybrid
        players=[other,other];players[seat]=policy;values=[]
        controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=110000+round_id*100+seat,inference_rows=16384)
        saved=[]
        if (OUT/'matches.jsonl').exists():
            saved=[json.loads(line) for line in (OUT/'matches.jsonl').read_text().splitlines() if line]
            saved=[r for r in saved if r['round']==round_id and r['opponent']==opponent and r['seat']==seat]
        values=[r['controlled'] for r in saved]
        for i in range(len(saved),a.eval_games if opponent=='H152' else a.d1_games):
            if (OUT/'PAUSE').exists():raise InterruptedError('PAUSE requested; completed trajectories retained')
            # Per-trajectory independent RNG makes partial evaluation resumes exact.
            trajectory_rng=np.random.default_rng(a.seed+round_id*100000+seat*10000+i+(50000000 if opponent=='D1' else 0))
            controls.generator.manual_seed(a.seed+round_id*100000+seat*10000+i+70000000)
            record=play(d,t,players,trajectory_rng,control=controls,tracked=seat);values.append(record['controlled'])
            with (OUT/'matches.jsonl').open('a') as f:f.write(json.dumps(dict(round=round_id,opponent=opponent,seat=seat,index=i,**record))+'\n')
            log(stage='evaluation',round=round_id,opponent=opponent,seat=seat,completed=i+1,score=stats(values),seconds=time.perf_counter()-start)
        results[f'P{seat+1}']=stats(values)
        del policy,other,players,controls;gc.collect();torch.cuda.empty_cache()
    del opening;gc.collect();torch.cuda.empty_cache()
    row=dict(round=round_id,opponent=opponent,seconds=time.perf_counter()-start,scores=results)
    with (OUT/'evaluations.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    log(stage='evaluation_complete',**row)
    report(f"Round {round_id}, {opponent}:\n\n```json\n{json.dumps(row,indent=2)}\n```")
    return row

def main(a):
    global OUT,REPORT
    OUT=Path(a.out)
    if a.smoke:REPORT=OUT/'smoke_report.md'
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        import subprocess
        with (OUT/'training.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
        print(json.dumps(dict(pid=p.pid)));return
    import fcntl
    lock=(OUT/'worker.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        print('An existing worker owns this output directory; no second run started.',flush=True);return
    atomic(OUT/'worker.json',dict(pid=os.getpid(),started=time.time()))
    d,t,c=setup();net=load_net(d,t,c);optimizer=torch.optim.Adam(net.parameters(),lr=a.lr)
    torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    rng=np.random.default_rng(a.seed);pending=collections.deque(maxlen=a.labels*8);replay=[];start_round=0;pending_eval=None
    checkpoint=OUT/'checkpoint.pt'
    config=vars(a).copy();config.pop('launch');config.pop('rounds')
    source={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path('scripts/pbs_sog.py'),Path('scripts/pbs_sog_evaluation.py'),Path(__file__))}
    receipt=OUT/'source_receipt.json'
    if receipt.exists():
        if json.loads(receipt.read_text())!=source:raise ValueError('Solver changed since checkpoint: use a new output directory')
    else:atomic(receipt,source)
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert state['config']==config,'Refuse accidental recipe change on resume'
        net.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
        pending.extend(state['pending']);replay=state['replay'];start_round=state['round']+1
        rng.bit_generator.state=state['rng'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state(state['cuda_rng'])
        if not state.get('evaluation_complete',False):pending_eval=state['round']
    else:
        atomic(OUT/'recipe.json',config)
        digest=hashlib.sha256()
        for name,p in net.named_parameters():digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
        atomic(OUT/'initial_network.json',dict(policy='canonical A011 value network',network_config=net.config(),
            parameter_sha256=digest.hexdigest(),torch_version=torch.__version__,cuda=torch.version.cuda))
        report('Learning recipe:\n\n```json\n'+json.dumps(config,indent=2)+'\n```')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    def finish_evaluation(i):
        if i%a.eval_every==0 or (a.d1_every>0 and i%a.d1_every==0):
            s=search_for(a,d,t,net);x=d.new_ones(1,len(d))/len(d)
            with torch.no_grad():opening=s.solve(0,x,x,updates=a.opening_updates)
            if i%a.eval_every==0:evaluate(a,d,t,net,rng,i,hybrid,shared=(s,opening))
            if a.d1_every>0 and i%a.d1_every==0:evaluate(a,d,t,net,rng,i,hybrid,'D1',shared=(s,opening))
            del opening;gc.collect();torch.cuda.empty_cache()
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        state.update(evaluation_complete=True,rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        save(checkpoint,state)
    if pending_eval is not None:finish_evaluation(pending_eval)
    round_id=start_round
    while a.rounds<0 or round_id<start_round+a.rounds:
        if (OUT/'PAUSE').exists():log(stage='paused',round=round_id);return
        if shutil.disk_usage(OUT).free<2*2**30:
            log(stage='disk_guard',round=round_id,message='Less than 2 GiB free; resumable checkpoint retained');return
        start=time.perf_counter();log(stage='round_start',round=round_id)
        collection=collect(a,d,t,net,pending,rng,round_id)
        data,labelseconds=labels(a,d,t,net,pending,rng,round_id)
        # Exact-input duplicates stay in one heldout split; avoid excess weight.
        unique={r['key']:r for r in replay+data};replay=list(unique.values())[-a.replay:]
        fit=fitting(a,net,replay,optimizer,round_id)
        state=dict(config=config,round=round_id,model=net.state_dict(),optimizer=optimizer.state_dict(),
            evaluation_complete=False,
            replay=replay,pending=list(pending),rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        save(checkpoint,state)
        save(OUT/f'policy_{round_id:04d}.pt',dict(round=round_id,model={k:v.detach().cpu() for k,v in net.named_parameters()},
            config=config,network_config=net.config(),source=source))
        log(stage='round_complete',round=round_id,new_labels=len(data),replay=len(replay),collection=collection,
            source_counts=dict(collections.Counter(r['source'] for r in data)),
            label_seconds=labelseconds,fit=fit,seconds=time.perf_counter()-start)
        report(f"Round {round_id}: {len(data)} new labels, replay {len(replay)}; collection {collection['seconds']:.1f}s, "
            f"teachers {labelseconds:.1f}s, fitting {fit['seconds']:.1f}s; held-out RMSE {fit['heldout_before']:.5f} -> {fit['heldout_after']:.5f}.")
        finish_evaluation(round_id)
        round_id+=1
    log(stage='complete',round=round_id-1)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--rounds',type=int,default=-1)
    p.add_argument('--out',default=str(OUT));p.add_argument('--smoke',action='store_true')
    for name,default in [('updates',256),('opening-updates',1024),('teacher-updates',512),('selection-updates',16),
        ('passes',2),('extra-edges',4096),('refresh',1),('chunk',16384),('terminal-cutoff',10),('games',16),
        ('labels',1024),('batch',8),('fit-steps',1000),('fit-batch',512),('replay',32768),
        ('eval-games',16),('eval-every',2),('d1-games',4),('d1-every',4),('seed',2026112001)]:
        p.add_argument('--'+name,type=int,default=default)
    p.add_argument('--lr',type=float,default=5e-5)
    try:main(p.parse_args())
    except InterruptedError as exc:
        log(stage='paused',reason=str(exc))
    except Exception:
        log(stage='failed',error=traceback.format_exc());raise
