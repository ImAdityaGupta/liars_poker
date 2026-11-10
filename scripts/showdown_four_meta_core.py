"""Asymmetric four-claim restricted games and batched frozen continuations.

Values use P1 +/-1 utility. Public histories use the same colex ordering as
HybridPrefix. A menu choice is private to the opponent, after four claims.
"""
from collections import OrderedDict
from itertools import combinations
from math import comb
from pathlib import Path
import json
import os
import shutil
import time

import numpy as np
import torch

from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator
from liars_poker.serialization import load_policy
from liars_poker.training.hybrid_prefix import PrefixLayout


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2)); tmp.replace(path)


def read_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def load(directory, device='cuda'):
    policy, _ = load_policy(str(directory))
    policy.device = torch.device(device)
    policy.model_p1.to(device).eval(); policy.model_p2.to(device).eval()
    return policy


def public_histories(k, depth=4):
    result = np.empty((comb(k, depth), depth), dtype=np.int16)
    for h in combinations(range(k), depth):
        result[sum(comb(c, j+1) for j, c in enumerate(h))] = h
    return result


def fill_unvisited_prefix(table, baseline, layout):
    """Restore untouched rows in packed order, without padded GPU index tables.

    Colex histories with the same last claim are contiguous and have identical
    row width. Average weights are nonnegative, so a zero row sum means unvisited.
    """
    offset=0
    groups=([(layout.k,1)] if layout.depth==0 else
            [(layout.k-last,comb(last,layout.depth-1))
             for last in range(layout.depth-1,layout.k)])
    for width,public_count in groups:
        end=offset+public_count*layout.h*width
        rows=table[offset:end].view(-1,width)
        original=baseline[offset:end].view(-1,width)
        empty=rows.sum(1)==0
        rows[empty]=original[empty]
        offset=end
    assert offset==table.numel()
    return table


def group_histories(history, hand=None):
    """Collision-free packed keys; sort two integers instead of 69 floats."""
    k=history.shape[1]
    if k>112:raise ValueError('Packed keys currently support at most 112 claims')
    parts=[]
    for begin in (0,56):
        chunk=history[:,begin:min(begin+56,k)].long()
        shift=torch.arange(chunk.shape[1],device=history.device,dtype=torch.long)
        parts.append((chunk<<shift).sum(1))
    if hand is not None:
        if bool((hand>=128).any()) and k>104:
            raise ValueError('Too many hand bits for packed key')
        parts[1]+=hand.long()<<max(0,k-56)
    key=torch.stack(parts,1)
    _,inv=torch.unique(key,dim=0,return_inverse=True)
    first=torch.full((int(inv.max())+1,),len(inv),device=history.device,dtype=torch.long)
    first.scatter_reduce_(0,inv,torch.arange(len(inv),device=history.device),reduce='amin')
    return first,inv


class Game(TensorD1Evaluator):
    def __init__(self, policy):
        super().__init__(policy, inference_rows=65536, parent_chunk=16)
        n0, n1 = map(len, self.hands)
        marginal = torch.diff(torch.cat((self.hand_cdf[0].new_zeros(1), self.hand_cdf[0])))
        joint = marginal[:, None] * self.blockers[0] / self.blockers[0].sum(1, keepdim=True)
        self.pairs = joint.nonzero()
        self.weights = joint[self.pairs[:, 0], self.pairs[:, 1]]
        self.pair_index = torch.full((n0, n1), -1, device=self.device, dtype=torch.long)
        self.pair_index[self.pairs[:, 0], self.pairs[:, 1]] = torch.arange(len(self.pairs), device=self.device)
        self.choose = torch.tensor([[comb(c,j+1) for c in range(self.k)] for j in range(4)], device=self.device)
        self.public = public_histories(self.k)

    def hid(self, claims):
        return self.choose[torch.arange(claims.shape[1], device=self.device)[None], claims.long()].sum(1)

    def history(self, claims):
        h = torch.zeros((len(claims), self.k), device=self.device)
        if claims.shape[1]: h.scatter_(1, claims.long(), 1)
        return h

    def terminal(self, last, pair, actor):
        value = self.truth[0][pair[:, 0], pair[:, 1], last].float()*2-1
        return value if actor == 1 else -value

    @torch.inference_mode()
    def actual_probs(self, history, hands, actor):
        # Only actual acting hands are queried, in large device microbatches.
        result = []
        for start in range(0, len(history), self.inference_rows):
            h = history[start:start+self.inference_rows]
            x = torch.cat((self.hands[actor][hands[start:start+len(h)]], h), 1)
            logits = self.policy._model(actor)(self.policy.encoder.extend_torch(x))
            result.append(logits.masked_fill(~self.legal[self.last(h)+1], -torch.inf).softmax(-1))
        return torch.cat(result)


class D1Oracle:
    """A full receding D1 policy, with public-state/all-hand choice caching.

Beliefs depend on the frozen TARGET's action probabilities and card removal,
never on the actual hidden target hand supplied to continuation rollouts.
Unreachable information sets deterministically choose CALL (first legal at
the opening), matching zero counterfactual-value tie breaking.
"""
    def __init__(self, policy, seat, cache_size=40000, public_batch=256, child_batch=512):
        self.g = Game(policy); self.seat = seat
        self.public_batch,self.child_batch=public_batch,child_batch
        self.cache = OrderedDict(); self.cache_size = cache_size
        self.stats = dict(hits=0, misses=0, seconds=0.)

    @torch.inference_mode()
    def rows(self, histories, return_mapping=False):
        g, seat = self.g, self.seat
        # Only unique public histories cross the CPU boundary, never trajectories.
        first,inv=group_histories(histories);unique=histories[first]
        keys = [row.tobytes() for row in np.packbits(unique.cpu().numpy().astype(np.uint8), axis=1)]
        missing = [i for i,k in enumerate(keys) if k not in self.cache]
        self.stats['hits'] += len(keys)-len(missing); self.stats['misses'] += len(missing)
        start = time.perf_counter()
        computed = {}
        for begin in range(0, len(missing), self.public_batch):
            idx = missing[begin:begin+self.public_batch]
            h = unique[idx]
            rows = self.compute(h).cpu().numpy().astype(np.int16)
            for j, row in zip(idx, rows):
                computed[keys[j]] = row
        # Keep requested rows alive even when the request exceeds cache capacity.
        result = np.stack([computed[k] if k in computed else self.cache[k] for k in keys])
        self.cache.update(computed)
        while len(self.cache) > self.cache_size: self.cache.popitem(last=False)
        self.stats['seconds'] += time.perf_counter()-start
        table=torch.as_tensor(result, device=g.device, dtype=torch.long)
        return (table,inv) if return_mapping else table[inv]

    @torch.inference_mode()
    def compute(self, histories):
        g, seat = self.g, self.seat
        n = len(g.hands[seat]); opp = 1-seat
        reach = torch.ones((len(histories), len(g.hands[opp])), device=g.device, dtype=torch.float64)
        # Group calls to network by prefix length. Histories can have mixed depth.
        claims = torch.where(histories.bool(), g.indices, g.k).sort(1).values
        for d in range(opp, int(histories.sum(1).max()), 2):
            active = (claims[:, d] < g.k).nonzero().flatten()
            if not len(active): continue
            prefix = torch.zeros((len(active),g.k),device=g.device)
            if d: prefix.scatter_(1, claims[active,:d], 1)
            unique, inv = torch.unique(prefix,dim=0,return_inverse=True)
            probs = g.probabilities(unique,opp)[inv]
            likelihood = probs.gather(2,(claims[active,d]+1)[:,None,None].expand(-1,probs.shape[1],1)).squeeze(2)
            reach[active] *= likelihood.double()
            # Scale away small common factors; preserves conditional probabilities.
            reach[active] /= reach[active].amax(1,keepdim=True).clamp_min(1e-300)
        belief = g.blockers[seat][None]*reach[:,None]
        mass = belief.sum(-1,keepdim=True)
        belief /= mass.clamp_min(1e-300)
        last = g.last(histories)
        values = torch.full((len(histories),n,g.k+1),-torch.inf,device=g.device,dtype=torch.float64)
        true = g.truth[seat][:,:,last.clamp_min(0)].permute(2,0,1)
        values[:,:,0] = (belief*(1-true)).sum(-1)
        values[last<0,:,0] = -torch.inf
        parent, claim = g.legal[last+1,1:].nonzero(as_tuple=True)
        # Bound child payoff tensors independently of the number of trajectories.
        for begin in range(0,len(parent),self.child_batch):
            pp, cc = parent[begin:begin+self.child_batch],claim[begin:begin+self.child_batch]
            child=histories[pp].clone();child[torch.arange(len(pp),device=g.device),cc]=1
            p=g.probabilities(child,opp).double();p/=p.sum(-1,keepdim=True)
            payoff=torch.einsum('cna,hna->chn',p[:,:,1:],1-g.truth[seat])
            payoff+=p[:,None,:,0]*g.truth[seat][:,:,cc].permute(2,0,1)
            values[pp,:,cc+1]=(payoff*belief[pp]).sum(-1)
        return (values >= values.amax(-1,keepdim=True)-1e-12).long().argmax(-1)

    def actions(self, histories, hands):
        # Select actual private hands BEFORE expanding to trajectories. Expanding
        # [unique histories, all hands] by inv first needlessly allocates many GB.
        table,inv=self.rows(histories,return_mapping=True)
        return table[inv,hands]


@torch.inference_mode()
def rollout(g, public, *, replicas=8, oracle=None, seed=1, trajectory_batch=131072):
    """All compatible pairs; exact CALL integration, sampled conditional raises.

Each replicate shares a behavioral action draw across hidden opposite hands.
This changes covariance, not any leaf's marginal expectation, and permits
inference once per (history, acting hand) rather than per pair/replicate.
"""
    torch.manual_seed(seed)
    device=g.device; n=len(g.pairs); total=len(public)*n*replicas
    result=torch.zeros(total,device=device)
    public=torch.as_tensor(public,device=device,dtype=torch.long)
    for offset in range(0,total,trajectory_batch):
        ids=torch.arange(offset,min(total,offset+trajectory_batch),device=device)
        pairs=g.pairs[(ids//replicas)%n]
        history=g.history(public[ids//(n*replicas)])
        mass=torch.ones(len(ids),device=device)
        for depth in range(4,g.k+1):
            if not len(ids):break
            actor=depth%2;last=g.last(history)
            terminal=last==g.k-1
            if terminal.any():
                result[ids[terminal]]+=mass[terminal]*g.terminal(last[terminal],pairs[terminal],actor)
            keep=~terminal
            ids,pairs,history,mass=(v[keep] for v in (ids,pairs,history,mass))
            if not len(ids):break
            if oracle is not None and actor==oracle.seat:
                choice=oracle.actions(history,pairs[:,actor])
                call=(choice==0).float()
            else:
                # Grouping includes private acting hand, never the hidden hand.
                first,inv=group_histories(history,pairs[:,actor])
                p=g.actual_probs(history[first],pairs[first,actor],actor)
                call=p[inv,0]
                cdf=p[:,1:].cumsum(1)
                uniforms=torch.rand((len(first),replicas),device=device)
                choices=torch.searchsorted(cdf.contiguous(),(uniforms*cdf[:,-1:]).contiguous(),right=True).clamp_max(g.k-1)+1
                choice=choices[inv,ids%replicas]
            value=g.terminal(g.last(history),pairs,actor)
            result[ids]+=mass*call*value
            mass*=1-call
            keep=(choice>0)&(mass>0)
            ids,pairs,history,mass,choice=(v[keep] for v in (ids,pairs,history,mass,choice))
            if len(ids):history[torch.arange(len(ids),device=device),choice-1]=1
        if len(ids):raise RuntimeError('Continuation did not terminate')
    return result.reshape(len(public),n,replicas).mean(2).cpu().numpy()


class Columns:
    """Losslessly compressed FP16 blocks on disk, dense CPU arrays during solve."""
    def __init__(self, g, paths, include_call=False, gather_workers=0, layout='columns', loader_workers=0):
        self.g=g;self.arrays=[];self.include_call=include_call;self.values=None;self.gpu_values=None
        paths=list(paths)
        if layout not in ('columns','interleaved'):raise ValueError(layout)
        shape=(len(g.public),len(g.pairs))
        if layout=='interleaved':self.values=np.empty((*shape,len(paths)),np.float16)
        import zstandard as zstd
        def read_column(item):
            column,path=item
            meta=read_json(Path(path)/'manifest.json')
            if meta.get('complete') is not True: raise ValueError('Incomplete continuation column')
            shape=(len(g.public),len(g.pairs))
            if meta['shape']!=list(shape):raise ValueError('Continuation shape mismatch')
            a=np.empty(shape,np.float16) if self.values is None else self.values[:,:,column]
            for lo in range(0,shape[0],meta['block_size']):
                hi=min(shape[0],lo+meta['block_size'])
                raw=zstd.ZstdDecompressor().decompress((Path(path)/f'{lo:07d}.zst').read_bytes())
                a[lo:hi]=np.frombuffer(raw,np.float16).reshape(hi-lo,shape[1])
            return a
        if loader_workers>1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(loader_workers,len(paths))) as loader:
                self.arrays=list(loader.map(read_column,enumerate(paths)))
        else:
            self.arrays=[read_column(item) for item in enumerate(paths)]
        self.options=len(self.arrays)+int(include_call)
        self.configure_gather(gather_workers)

    def configure_gather(self,workers):
        from concurrent.futures import ThreadPoolExecutor
        if getattr(self,'pool',None) is not None:self.pool.shutdown()
        self.gather_workers=workers
        self.pool=ThreadPoolExecutor(max_workers=workers) if workers else None

    def close(self):
        if getattr(self,'pool',None) is not None:
            self.pool.shutdown();self.pool=None

    def stage_single_column(self,reserve_gib=8):
        """Single-column attacker solves fit in VRAM; no host gather needed."""
        if self.options!=1 or self.g.device.type!='cuda':return False
        free,_=torch.cuda.mem_get_info(self.g.device)
        if free<self.arrays[0].nbytes+reserve_gib*2**30:return False
        self.gpu_values=torch.as_tensor(self.arrays[0],device=self.g.device)
        self.arrays=[];self.values=None
        return True

    def gather(self,p,q):
        # Independent disjoint slices: no reductions, RNG, or precision changes.
        out=np.empty((len(p),len(self.arrays)),np.float32)
        if getattr(self,'values',None) is not None:
            def fused(lo,hi):out[lo:hi]=self.values[p[lo:hi],q[lo:hi]]
            if self.pool is None or self.gather_workers==1:fused(0,len(p))
            else:
                width=max(16384,(len(p)+self.gather_workers-1)//self.gather_workers)
                futures=[self.pool.submit(fused,lo,min(len(p),lo+width)) for lo in range(0,len(p),width)]
                for f in futures:f.result()
            return out
        def part(column,lo,hi):
            out[lo:hi,column]=self.arrays[column][p[lo:hi],q[lo:hi]]
        if self.pool is None:
            for i in range(len(self.arrays)):part(i,0,len(p))
        else:
            # At least one task/column, subdividing large requests across cores.
            chunks=max(1,(self.gather_workers+len(self.arrays)-1)//len(self.arrays))
            width=max(16384,(len(p)+chunks-1)//chunks)
            futures=[self.pool.submit(part,i,lo,min(len(p),lo+width))
                     for i in range(len(self.arrays)) for lo in range(0,len(p),width)]
            for f in futures:f.result()
        return out

    def lookup_selected(self, public, pair, option):
        """Fetch only the sampled menu column at a non-traverser leaf."""
        q=self.g.pair_index[pair[:,0],pair[:,1]]
        if self.gpu_values is not None:
            torch._assert_async((q>=0).all(),'Incompatible deal')
            return self.gpu_values[public,q].float()
        packed=torch.stack((public,q,option),1).cpu().numpy()
        p,q,choice=packed.T
        if (q<0).any():raise ValueError('Incompatible deal')
        out=np.empty(len(p),np.float32)
        def part(i):
            rows=np.flatnonzero(choice==i)
            if len(rows):out[rows]=self.arrays[i][p[rows],q[rows]]
        if self.pool is None:
            for i in range(len(self.arrays)):part(i)
        else:
            for future in [self.pool.submit(part,i) for i in range(len(self.arrays))]:future.result()
        return torch.as_tensor(out,device=self.g.device)

    def lookup(self, public, pair, last):
        q=self.g.pair_index[pair[:,0],pair[:,1]]
        if self.gpu_values is not None:
            torch._assert_async((q>=0).all(),'Incompatible deal')
            return self.gpu_values[public,q].float()[:,None]
        p=public.cpu().numpy();q=q.cpu().numpy()
        if (q<0).any():raise ValueError('Incompatible deal')
        if self.include_call:
            # CALL-only opponent: if opponent is P2, P1 first follows its suffix
            # at cut4. That value is a separate constructed exact column, NOT
            # immediate P1 CALL. Caller appends the exact column explicitly.
            raise ValueError('Use an explicit seat-correct CALL column')
        if self.gather_workers or self.values is not None:
            return torch.as_tensor(self.gather(p,q),device=self.g.device)
        values=[torch.as_tensor(a[p,q].astype(np.float32),device=self.g.device) for a in self.arrays]
        return torch.stack(values,1)


class FourCFR:
    """External-sampling CFR+, both early decisions, private opponent menu.

Sample chance from the true asymmetric deck. Sum all repeated-infoset regret
increments before clipping. Accumulate linear-weight average on the opposite
player's traversals. Export only the target seat's two tables.
"""
    def __init__(self,g,store,target,seed=123,fixed=None):
        self.g,self.store,self.target,self.fixed=g,store,target,fixed
        self.selected_leaf_lookup=False
        self.menu_owner=1-target;self.iteration=0;torch.manual_seed(seed)
        self.layouts=[PrefixLayout(g.policy.spec,d,g.device) for d in range(4)]
        self.regret=[torch.zeros(l.entries,device=g.device) for l in self.layouts]
        self.delta=[torch.zeros_like(r) for r in self.regret]
        self.average=[torch.zeros_like(r) for r in self.regret]
        shape=(len(g.public)*len(g.hands[self.menu_owner]),store.options)
        self.menu=torch.zeros(shape,device=g.device);self.menu_delta=torch.zeros_like(self.menu)

    def indices(self,claims,hands):
        claims=claims.long()
        d=claims.shape[1];l=self.layouts[d];k=self.g.k
        if d:
            last=claims[:,-1];width=k-last;public=self.g.hid(claims)
            cols=torch.arange(k+1,device=self.g.device)[None]
            local=torch.where(cols==0,0,cols-last[:,None]-1)
            legal=self.g.legal[last+1]
        else:
            width=torch.full_like(hands,k);public=torch.zeros_like(hands)
            local=torch.arange(-1,k,device=self.g.device)[None].expand(len(hands),-1)
            legal=self.g.legal[0].expand(len(hands),-1)
        local=local.clamp_min(0).minimum(width[:,None]-1)
        idx=l.starts[public,None]+hands[:,None]*width[:,None]+local
        return idx,legal

    @staticmethod
    def strategy(r,legal=None):
        if legal is None:legal=torch.ones_like(r,dtype=torch.bool)
        r=r*legal;total=r.sum(-1,keepdim=True)
        return torch.where(total>0,r/total.clamp_min(1e-30),legal/legal.sum(-1,keepdim=True))

    def probs(self,depth,idx,legal):
        if self.fixed is not None and depth%2==self.target:
            return self.strategy(self.fixed[depth][idx],legal)
        return self.strategy(self.regret[depth][idx],legal)

    @torch.inference_mode()
    def traverse(self,claims,pair,traverser,batch=8192):
        g=self.g;d=claims.shape[1]
        if d==4:
            public=g.hid(claims);row=public*len(g.hands[self.menu_owner])+pair[:,self.menu_owner]
            p=self.strategy(self.menu[row])
            if traverser==self.menu_owner:
                v=self.store.lookup(public,pair,claims[:,-1])
                mean=(p*v).sum(1)
                self.menu_delta.index_add_(0,row,(v-mean[:,None])*(1 if traverser==0 else -1))
                return mean
            action=torch.multinomial(p,1).squeeze(1)
            if self.selected_leaf_lookup:
                return self.store.lookup_selected(public,pair,action)
            v=self.store.lookup(public,pair,claims[:,-1])
            return v[torch.arange(len(v),device=g.device),action]
        actor=d%2;idx,legal=self.indices(claims,pair[:,actor]);p=self.probs(d,idx,legal)
        if actor!=traverser:
            if not (self.fixed is not None and actor==self.target):
                self.average[d].index_add_(0,idx[legal],(self.iteration*p)[legal])
            action=torch.multinomial(p,1).squeeze(1)
            result=torch.zeros(len(pair),device=g.device)
            if d:
                call=action==0
                result[call]=g.terminal(claims[call,-1],pair[call],actor)
            active=(action>0).nonzero().flatten()
            for chunk in active.split(batch):
                next_claims=torch.cat((claims[chunk],(action[chunk]-1)[:,None]),1)
                result[chunk]=self.traverse(next_claims,pair[chunk],traverser,batch)
            return result
        values=torch.zeros_like(p)
        if d: values[:,0]=g.terminal(claims[:,-1],pair,actor)
        rows,actions=legal[:,1:].nonzero(as_tuple=True)
        for begin in range(0,len(rows),batch):
            rr,aa=rows[begin:begin+batch],actions[begin:begin+batch]
            child=torch.cat((claims[rr],aa[:,None]),1)
            values[rr,aa+1]=self.traverse(child,pair[rr],traverser,batch)
        mean=(p*values).sum(1)
        advantage=(values-mean[:,None])*(1 if actor==0 else -1)
        self.delta[d].index_add_(0,idx[legal],advantage[legal])
        return mean

    @torch.inference_mode()
    def update(self,deals=4096,microbatch=256,parent_batch=8192):
        self.iteration+=1;start=time.perf_counter()
        for player in (0,1):
            for d in range(player,4,2):self.delta[d].zero_()
            if player==self.menu_owner:self.menu_delta.zero_()
            for lo in range(0,deals,microbatch):
                count=min(microbatch,deals-lo)
                pairs=self.g.pairs[torch.multinomial(self.g.weights,count,replacement=True)]
                self.traverse(torch.empty((count,0),device=self.g.device,dtype=torch.long),pairs,player,parent_batch)
            for d in range(player,4,2):self.regret[d].add_(self.delta[d],alpha=1/deals).clamp_min_(0)
            if player==self.menu_owner:self.menu.add_(self.menu_delta,alpha=1/deals).clamp_min_(0)
        if self.g.device.type=='cuda':torch.cuda.synchronize()
        return dict(iteration=self.iteration,seconds=time.perf_counter()-start,deals_per_seat=deals)

    def checkpoint(self,path):
        path=Path(path);tmp=path.with_suffix('.tmp')
        state=dict(iteration=self.iteration,regret=[x.cpu() for x in self.regret],
                        average=[x.cpu() for x in self.average],menu=self.menu.cpu(),
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if self.g.device.type=='cuda' else None)
        if path.suffix=='.zst':
            from scripts.showdown_meta_checkpoint import save_compressed
            result=save_compressed(state,path)
            print(__import__('json').dumps(dict(event='compressed_checkpoint',**result)),flush=True)
            # Only migrate the same solve's legacy checkpoint after verification.
            legacy=path.with_suffix('')
            if legacy.exists():legacy.unlink()
            return
        torch.save(state,tmp)
        tmp.replace(path)

    def restore(self,path):
        from scripts.showdown_meta_checkpoint import load_checkpoint
        state=load_checkpoint(path);self.iteration=state['iteration']
        for name in ('regret','average'):
            for dst,src in zip(getattr(self,name),state[name]):dst.copy_(src)
        self.menu.copy_(state['menu']);torch.set_rng_state(state['rng'])
        if state['cuda_rng'] is not None and self.g.device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'])

    def export(self,path,baseline,seat=None):
        path=Path(path);path.mkdir(parents=True,exist_ok=True)
        seat=self.target if seat is None else seat
        for name in ('metadata.json','blobs.npz'):
            dst=path/name
            if not dst.exists():
                try:os.link(Path(baseline)/name,dst)
                except OSError:shutil.copy2(Path(baseline)/name,dst)
        from liars_poker.training.prefix_storage import load_prefix, save_prefix
        state=load_prefix(baseline)
        for d in range(seat,4,2):
            # Unvisited rows deliberately retain the frozen policy, not uniform.
            table=self.average[d].cpu().clone();layout=self.layouts[d]
            fill_unvisited_prefix(table,state['average'][d],layout)
            state['average'][d]=table
        save_prefix(path,state,store=Path(baseline).resolve().parent/'.policy_components')
        write_json(path/'READY.json',dict(iteration=self.iteration,target=seat,cutoff=4))


@torch.inference_mode()
def exact_call_values(g, public, target):
    claims=torch.as_tensor(public,device=g.device,dtype=torch.long)
    last=claims[:,-1];pairs=g.pairs
    truth=g.truth[0].float()*2-1
    call=-truth[:,:,last].permute(2,0,1)
    if target==1:
        values=call  # P1 is the CALL-only opponent and acts at cut4.
    else:
        p=g.probabilities(g.history(claims),0)
        values=p[:,:,0,None]*call+torch.einsum('cha,hna->chn',p[:,:,1:],truth)
    return values[:,pairs[:,0],pairs[:,1]].cpu().numpy()
