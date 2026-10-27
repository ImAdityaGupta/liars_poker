"""Range-sampled P2 two-decision attack against a fixed P1 prefix and suffix.

No hidden-hand-conditioned action selection: each row belongs to (c,r,a,P2 hand).
All actions share sampled P1 hands and random numbers; CALL is exact.
"""
import os
os.environ.setdefault('OMP_NUM_THREADS','1');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,hashlib,json,multiprocessing as mp,queue,sys,time,traceback
from itertools import combinations
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.cfr69_neural_suffix_policy import SuffixPolicy,responder
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution,BatchedOpeningRollout
from scripts.run_cfr69_nested_table_first import fallback_policy_rows,write_json
from scripts.benchmark_cfr69_p2_four_claim import cached_p2

BASE='artifacts/cfr69_opening_rollout_bench_20261020/base_policy'
HYBRID='artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i'
M10='artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000'

def load_target(root,target):
    folder=Path(root)/target;folder.mkdir(parents=True,exist_ok=True)
    suffix=HYBRID+'/average_policy' if target=='S' else BASE
    prefix=HYBRID if target=='S' else M10
    if target=='B':
        prefix=folder/'seed_b'
        if not (prefix/'complete.json').exists():
            prefix.mkdir(exist_ok=True);e=BatchedOpeningRollout(BASE,'cuda')
            np.save(prefix/'opening.npy',fallback_policy_rows(e,0,np.empty((1,0),np.uint8))[0,:,1:].cpu().numpy())
            np.save(prefix/'response.npy',fallback_policy_rows(e,0,np.array(list(combinations(range(69),2)),np.uint8)).cpu().numpy())
            write_json(prefix/'complete.json',dict(source=BASE))
    return SuffixPolicy(suffix,prefix,prefix_mode='p1'),str(suffix),str(prefix)

@torch.inference_mode()
def continuations(e,roots,h0,h1,draws):
    """Mixed four-claim histories: P1 neural suffix, frozen full D1 at every P2 turn."""
    n=len(h0);device=e.device
    hand0=torch.as_tensor(h0,device=device,dtype=torch.long);hand1=torch.as_tensor(h1,device=device,dtype=torch.long)
    history=torch.zeros((n,69),device=device);rr=torch.as_tensor(roots,device=device,dtype=torch.long)
    history.scatter_(1,rr,1);last=rr[:,-1];ids=torch.arange(n,device=device)
    mass=torch.ones(n,device=device);result=torch.zeros(n,device=device)
    draws=torch.as_tensor(draws,device=device)
    for depth in range(4,70):
        if not len(ids):break
        if depth%2:
            choices=e._response_actions(history,last,hand1,depth,seat=1)
            call=(choices==-1).float()
        else:
            probs=cached_p2(e,history,hand0)
            call=probs[:,0]
        sign=torch.where(e.truth[last,hand0,hand1],1.,-1.)*(1 if depth%2 else -1)
        result[ids]+=mass*call*sign;mass*=1-call
        keep=(mass>=1e-12)&(last<68)
        if not bool(keep.any()):break
        if depth%2:nxt=choices[keep]
        else:
            p=probs[keep,1:];u=draws[ids[keep],depth]*p.sum(1)
            nxt=(p.cumsum(1)<=u[:,None]).sum(1).clamp_max(68)
        assert bool((nxt>last[keep]).all())
        ids,hand0,hand1,mass,history=ids[keep],hand0[keep],hand1[keep],mass[keep],history[keep]
        history.scatter_(1,nxt[:,None],1);last=nxt
    return result.cpu().numpy()

class RootEvaluator:
    def __init__(self,root,target,samples=64,action_batch=4,seed=20268300):
        self.policy,self.suffix,self.prefix=load_target(root,target);self.br=responder(self.policy)
        self.e=self.policy.engine;self.samples=samples;self.action_batch=action_batch;self.seed=seed
        self.e.continuation_responder_seat=1
        self.pairs,w=deal_distribution(self.policy.spec,self.e.hands)
        self.joint=np.zeros((126,126),np.float64);self.joint[self.pairs[:,0],self.pairs[:,1]]=w
        self.opening,self.response=[t.cpu().numpy() for t in self.policy.prefix.tables]
        self.truth=self.e.truth.cpu().numpy();self.triples=np.array(list(combinations(range(69),3)),np.int16)
        self.lookup2={t:i for i,t in enumerate(combinations(range(69),2))}

    def evaluate(self,index):
        t=time.time();c,r,a=map(int,self.triples[index]);ys=np.arange(126)
        if getattr(self,'exact_pruning',False):
            from scripts.cfr69_two_reply_fast import ExactShortcutBR
            self.br.__class__=ExactShortcutBR
        weights=self.joint*self.opening[:,c,None]*self.response[self.lookup2[c,r],:,a+1,None]
        mass=weights.sum(0);active=np.flatnonzero(mass>0)
        certain_call=~((weights>0)&self.truth[a]).any(0)
        q=np.zeros((126,69-a),np.float64)
        q[:,0]=(weights*np.where(self.truth[a],1.,-1.)).sum(0)/np.where(mass>0,mass,1)
        hid=(1<<c)|(1<<r)|(1<<a)
        d1=np.full(126,-1,np.int16)
        if len(active):
            d1[active]=self.br.depth_one_choices_many([hid]*len(active),active,1,history_batch_size=32)
        stderr=np.zeros_like(q,dtype=np.float32)
        if len(active) and a<68:
            # Raising the final claim forces P1 to CALL; integrate over its hand
            # exactly instead of sampling an already terminal continuation.
            q[:,-1]=(weights*np.where(self.truth[68],-1.,1.)).sum(0)/np.where(mass>0,mass,1)
            rng=np.random.default_rng(np.random.SeedSequence([self.seed,index]))
            posterior=(weights[:,active]/mass[active]).T
            cdf=posterior.cumsum(1);cdf[:,-1]=1
            u=rng.random((len(active),self.samples))
            x=(u[:,:,None]>=cdf[:,None,:]).sum(2).astype(np.int64)
            y=np.broadcast_to(active[:,None],x.shape).copy()
            draws=rng.random((x.size,70),dtype=np.float32)
            if getattr(self,'exact_pruning',False):
                # Draw for the original active hand set first: preserve the
                # baseline's Monte Carlo streams for every retained action.
                retain=~certain_call[active]
                draws=draws.reshape(len(active),self.samples,70)[retain].reshape(-1,70)
                x=x[retain];y=y[retain]
                q[np.ix_(active[~retain],np.arange(1,68-a))]=np.nan
                active=active[retain]
            for lo in range(a+1,68,self.action_batch):
                if not len(active):break
                bids=np.arange(lo,min(68,lo+self.action_batch))
                roots=np.tile(np.array([c,r,a,0]),(len(bids)*x.size,1))
                roots[:,3]=np.repeat(bids,x.size)
                values=continuations(self.e,roots,np.tile(x.ravel(),len(bids)),np.tile(y.ravel(),len(bids)),
                                     np.tile(draws,(len(bids),1))).reshape(len(bids),len(active),self.samples)
                q[active[:,None],(bids-a)[None,:]]=values.mean(2).T
                stderr[active[:,None],(bids-a)[None,:]]=values.std(2,ddof=1).T/np.sqrt(self.samples)
        best=np.nanargmin(q,axis=1);best_action=np.where(best==0,-1,a+best).astype(np.int16)
        di=np.where(d1==-1,0,d1-a)
        assert np.all((di>=0)&(di<q.shape[1]))
        result=dict(index=index,mass=mass,best=best_action,d1=d1,
                    best_value=q[ys,best],d1_value=q[ys,di],q=q.astype(np.float32),stderr=stderr,
                    seconds=time.time()-t,active_hands=int((mass>0).sum()),rollout_hands=len(active),
                    q_evaluated=np.isfinite(q),exact_shortcuts=getattr(self,'exact_pruning',False))
        self.br._probs.rows.clear();self.br._reach.cache_clear();self.policy.cache.clear();self.e.later_choices.clear()
        return result

def worker(args,tasks,results):
    try:
        torch.set_num_threads(1);ev=RootEvaluator(args.root,args.target,args.samples,args.action_batch,args.seed)
        ev.exact_pruning=args.exact_shortcuts
        folder=Path(args.root)/args.target/'roots'
        while True:
            idx=tasks.get()
            if idx is None:break
            result=ev.evaluate(idx)
            path=folder/f'{idx:05d}.npz';tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as f:np.savez_compressed(f,**result)
            os.replace(tmp,path);results.put(dict(index=idx,seconds=result['seconds']))
        results.put(dict(finished=True))
    except BaseException:results.put(dict(error=traceback.format_exc()));raise

def build(args):
    root=Path(args.root);folder=root/args.target;folder.mkdir(parents=True,exist_ok=True);(folder/'roots').mkdir(exist_ok=True)
    p,suffix,prefix=load_target(root,args.target)
    files=[Path(suffix)/n for n in ('metadata.json','blobs.npz')]+list(p.prefix.files)
    identity=dict(target=args.target,suffix=suffix,prefix=prefix,samples=args.samples,seed=args.seed,action_batch=args.action_batch,
                  hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    if (folder/'identity.json').exists() and json.loads((folder/'identity.json').read_text())!=identity:raise ValueError('Attack identity changed')
    write_json(folder/'identity.json',identity);del p;torch.cuda.empty_cache()
    if args.count==52394:indices=np.arange(52394)
    else:
        edges=np.linspace(0,52394,args.count+1,dtype=int);rng=np.random.default_rng(831)
        indices=np.array([rng.integers(lo,hi) for lo,hi in zip(edges[:-1],edges[1:])])
    np.save(folder/'indices.npy',indices)
    ctx=mp.get_context('spawn');tasks=ctx.Queue();results=ctx.Queue();reused=0
    for idx in indices:
        path=folder/'roots'/f'{idx:05d}.npz'
        if path.exists():
            with np.load(path) as data:assert int(data['index'])==idx and np.isfinite(data['best_value']).all()
            reused+=1
        else:tasks.put(int(idx))
    for _ in range(args.workers):tasks.put(None)
    processes=[];start=time.time();done=reused;finished=0;worker_seconds=0
    try:
        for _ in range(args.workers):
            p=ctx.Process(target=worker,args=(args,tasks,results));p.start();processes.append(p)
        while finished<args.workers:
            try:r=results.get(timeout=10)
            except queue.Empty:
                if any(p.exitcode not in (None,0) for p in processes):raise RuntimeError('Attack worker exited')
                continue
            if 'error' in r:raise RuntimeError(r['error'])
            if r.get('finished'):finished+=1
            else:done+=1;worker_seconds+=r['seconds']
            write_json(folder/'progress.json',dict(status='building',target=args.target,completed=done,total=len(indices),
                reused=reused,seconds=time.time()-start,worker_seconds=worker_seconds,workers=args.workers))
        for p in processes:p.join()
        assert done==len(indices)
        info=dict(status='complete',completed=done,total=len(indices),seconds=time.time()-start,
                  worker_seconds=worker_seconds,reused=reused,samples=args.samples,workers=args.workers)
        write_json(folder/'build_complete.json',info);write_json(folder/'progress.json',info)
        print(json.dumps(info),flush=True)
    finally:
        tasks.cancel_join_thread();results.cancel_join_thread()
        for p in processes:
            if p.is_alive():p.terminate()
            p.join(timeout=5)

def backward(root,target):
    folder=Path(root)/target;t=time.time();ev=RootEvaluator(root,target)
    scores=np.full((2,69,126,70),np.inf,np.float64)
    for c in range(69):
        reach=ev.joint*ev.opening[:,c,None]
        call=(reach*np.where(ev.truth[c],1.,-1.)).sum(0)
        scores[:,c,:,0]=call
        for r in range(c+1,69):
            row=ev.response[ev.lookup2[c,r]]
            v=(reach*row[:,0,None]*np.where(ev.truth[r],-1.,1.)).sum(0)
            scores[:,c,:,r+1]=v
    second=np.full((52394,126),-1,np.int16)
    for idx,(c,r,a) in enumerate(ev.triples):
        with np.load(folder/'roots'/f'{idx:05d}.npz') as d:
            scores[0,c,:,r+1]+=d['mass']*d['d1_value']
            scores[1,c,:,r+1]+=d['mass']*d['best_value'];second[idx]=d['best']
    first=scores.argmin(3).astype(np.int16)-1
    np.savez(folder/'attacker.npz',first_one=first[0],first_two=first[1],second=second)
    result=dict(seconds=time.time()-t,one_prediction_p1_win=float((1+scores[0].min(2).sum())/2),
                two_prediction_p1_win=float((1+scores[1].min(2).sum())/2),
                warning='Training predictions have action-selection bias; use independent replay scores')
    write_json(folder/'optimization.json',result);return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--target',choices=['M10','B','S'],required=True)
    ap.add_argument('--samples',type=int,default=64);ap.add_argument('--action-batch',type=int,default=4)
    ap.add_argument('--workers',type=int,default=4);ap.add_argument('--count',type=int,default=52394);ap.add_argument('--seed',type=int,default=20268300)
    ap.add_argument('--exact-shortcuts',action='store_true')
    ap.add_argument('--backward',action='store_true');a=ap.parse_args();torch.set_num_threads(1)
    if a.backward:print(backward(a.root,a.target))
    else:build(a)
