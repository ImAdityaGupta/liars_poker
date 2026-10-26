"""Four-action external-sampling CFR+ with compact P2 second-decision rows.

Both players' first two decisions are explicit. P1 additionally chooses a
continuation option by its private hand after four claims. Only P2's average
policy is accumulated. Regret increments are summed before each CFR+ clip.
"""
from itertools import combinations
from pathlib import Path
import math
import time
import numpy as np
import torch

from scripts.run_cfr69_nested_table_first import fallback_policy_rows, NestedTableCFR, write_json


def packed_sample(cdf, starts, width, uniforms):
    """Inverse CDF with seven bounded searches, fused into one GPU kernel."""
    lo = torch.zeros_like(starts)
    hi = width-1
    for _ in range(7):
        mid = (lo+hi)//2
        right = uniforms >= cdf[starts+mid]
        lo = torch.where(right,mid+1,lo)
        hi = torch.where(right,hi,mid)
    return lo


class FourActionCFR:
    strategy = staticmethod(NestedTableCFR.strategy)

    def __init__(self, engine, pairs, weights, store, seed=20261024, fallback=None, cached_opponent=False):
        self.engine, self.store = engine, store
        self.k, self.n = engine.n_claims, len(engine.hands)
        self.pairs, self.weights = np.asarray(pairs), np.asarray(weights)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        self.device = engine.device
        self.iteration = 0
        self.sample = lambda p: torch.multinomial(p, 1).squeeze(1)
        k, n, device = self.k, self.n, self.device
        self.public2 = np.asarray(list(combinations(range(k), 2)), np.int64)
        self.public3 = np.asarray(list(combinations(range(k), 3)), np.int64)
        self.p2index = torch.full((k, k), -1, dtype=torch.int64, device=device)
        self.p3index = torch.full((k, k, k), -1, dtype=torch.int64, device=device)
        for arr, index in ((self.public2, self.p2index), (self.public3, self.p3index)):
            index[tuple(torch.as_tensor(arr.T, device=device))] = torch.arange(len(arr), device=device)
        widths = k-self.public3[:, -1]
        self.widths = torch.as_tensor(widths, device=device)
        offsets = np.r_[0, np.cumsum(widths*n)]
        self.second_offsets = torch.as_tensor(offsets[:-1], device=device)
        self.quad_base = torch.as_tensor(np.r_[0, np.cumsum(widths-1)][:-1], device=device)
        self.positions = torch.arange(k+1, device=device)
        self.pair_index = torch.full((n,n), -1, dtype=torch.int64, device=device)
        self.pair_index[torch.as_tensor(pairs[:,0].astype(np.int64), device=device),
                        torch.as_tensor(pairs[:,1].astype(np.int64), device=device)] = torch.arange(len(pairs), device=device)
        if fallback is None:
            self.open_fallback = fallback_policy_rows(engine, 0, np.empty((1,0), np.uint8))[0,:,1:]
            self.first_fallback = fallback_policy_rows(engine, 1, np.arange(k)[:,None]).reshape(-1,k+1)
            self.response_fallback = fallback_policy_rows(engine, 0, self.public2).reshape(-1,k+1)
            self.second_fallback = torch.empty(int(offsets[-1]), device=device)
            for lo in range(0, len(self.public3), 256):
                hi = min(lo+256, len(self.public3))
                probs = fallback_policy_rows(engine, 1, self.public3[lo:hi], batch_size=256)
                last = torch.as_tensor(self.public3[lo:hi,-1], device=device)
                # Preserve CALL, followed by legal raises in increasing order.
                legal = torch.cat((torch.ones((hi-lo,1), dtype=torch.bool, device=device),
                                   engine.claim_indices[None] > last[:,None]), dim=1)
                self.second_fallback[offsets[lo]:offsets[hi]] = probs[legal[:,None,:].expand(-1,n,-1)]
        else:
            for name in ('open','first','response','second'):
                setattr(self, name+'_fallback', fallback[name].clone())
        for name in ('open','first','response','second'):
            r = torch.zeros_like(getattr(self, name+'_fallback'))
            setattr(self, name+'_regret', r)
            setattr(self, name+'_delta', torch.zeros_like(r))
        self.first_average = torch.zeros_like(self.first_regret)
        self.second_average = torch.zeros_like(self.second_regret)
        self.menu_options = store.menu_options
        self.menu_regret = torch.zeros((math.comb(k,4)*n, self.menu_options), device=device)
        self.menu_delta = torch.zeros_like(self.menu_regret)
        self.menu_fallback = torch.zeros(self.menu_options, device=device)
        self.menu_fallback[0] = 1
        self.stage_seconds = dict(p1=0., p2=0., apply=0.)
        self.cached_opponent = cached_opponent
        if cached_opponent:
            self.fast_sample = torch.compile(packed_sample,fullgraph=True,dynamic=True)
            self.second_policy = torch.empty_like(self.second_regret)
            self.second_cdf = torch.empty_like(self.second_regret)
            self.second_visits = torch.zeros(len(self.public3)*n,dtype=torch.int32,device=device)
            self.second_groups = []
            for width in np.unique(widths):
                pub = torch.as_tensor(np.nonzero(widths==width)[0],device=device)
                row = (pub[:,None]*n+torch.arange(n,device=device)[None]).reshape(-1)
                start = (self.second_offsets[pub,None]+torch.arange(n,device=device)[None]*int(width)).reshape(-1)
                self.second_groups.append((int(width),row,start))

    def refresh_opponent(self):
        self.first_policy = self.strategy(self.first_regret,self.first_fallback)
        cdf = self.first_policy.cumsum(1)
        cdf[:,-1] = 1
        self.first_cdf = cdf.reshape(-1)
        self.second_visits.zero_()
        for width,row,start in self.second_groups:
            idx = start[:,None]+torch.arange(width,device=self.device)[None]
            probs = self.strategy(self.second_regret[idx],self.second_fallback[idx])
            cdf = probs.cumsum(1)
            cdf[:,-1] = 1
            self.second_policy[idx] = probs
            self.second_cdf[idx] = cdf

    def finish_second_average(self):
        for width,row,start in self.second_groups:
            idx = start[:,None]+torch.arange(width,device=self.device)[None]
            self.second_average[idx] += self.iteration*self.second_policy[idx]*self.second_visits[row,None]

    def deals(self, count):
        p = self.pairs[self.rng.choice(len(self.pairs), count, p=self.weights)]
        return tuple(torch.as_tensor(p[:,i].astype(np.int64), device=self.device) for i in (0,1))

    def second_strategy(self, public, hand):
        width = self.widths[public]
        legal = self.positions[None] < width[:,None]
        index = self.second_offsets[public,None] + hand[:,None]*width[:,None] + self.positions[None].clamp_max(self.k)
        # Invalid padded entries address the row's CALL entry, then are masked.
        index = torch.where(legal, index, self.second_offsets[public,None]+hand[:,None]*width[:,None])
        probs = (self.second_policy[index]*legal if self.cached_opponent else
                 self.strategy(self.second_regret[index]*legal, self.second_fallback[index]*legal))
        return probs, index, legal

    def add_second(self, target, index, legal, value):
        target.index_add_(0, index[legal], value[legal])

    def leaf(self, public, h0, h1, selected=None):
        return self.store.lookup(public, self.pair_index[h0,h1], selected)

    @torch.inference_mode()
    def p1_batch(self, count, value_batch=500000, parent_batch=32768, deals=None):
        h0,h1 = self.deals(count) if deals is None else deals
        k,n = self.k,self.n
        h0c,h1c = [x[:,None].expand(-1,k).reshape(-1) for x in (h0,h1)]
        c = torch.arange(k, device=self.device).repeat(count)
        frow = c*n+h1c
        if self.cached_opponent:
            counts = torch.bincount(frow,minlength=self.k*self.n)
            self.first_average.add_(self.iteration*self.first_policy*counts[:,None])
            choice = self.fast_sample(self.first_cdf,frow*(k+1),torch.full_like(frow,k+1),
                                      torch.rand(len(frow),device=self.device))
        else:
            first = self.strategy(self.first_regret[frow], self.first_fallback[frow])
            self.first_average.index_add_(0, frow, self.iteration*first)
            choice = self.sample(first)
        root_value = torch.where(self.engine.truth[c,h0c,h1c], 1., -1.)
        active = torch.nonzero(choice > 0).squeeze(1)
        ca,ra,x,y = c[active],choice[active]-1,h0c[active],h1c[active]
        rrow = self.p2index[ca,ra]*n+x
        response = self.strategy(self.response_regret[rrow], self.response_fallback[rrow])
        response_values = torch.zeros_like(response)
        response_values[:,0] = torch.where(self.engine.truth[ra,x,y], -1., 1.)
        legal = self.engine.claim_indices[None] > ra[:,None]
        rows,actions = torch.nonzero(legal, as_tuple=True)
        leaf_rows = 0
        for lo in range(0,len(rows),parent_batch):
            rr,aa = rows[lo:lo+parent_batch],actions[lo:lo+parent_batch]
            xx,yy = x[rr],y[rr]
            triple = self.p3index[ca[rr],ra[rr],aa]
            if self.cached_opponent:
                row = triple*n+yy
                self.second_visits.index_add_(0,row,torch.ones_like(row,dtype=torch.int32))
                width = self.widths[triple]
                start = self.second_offsets[triple]+yy*width
                pick = self.fast_sample(self.second_cdf,start,width,torch.rand(len(row),device=self.device))
            else:
                probs, index, valid = self.second_strategy(triple,yy)
                self.add_second(self.second_average,index,valid,self.iteration*probs)
                pick = self.sample(probs)
            child = torch.where(self.engine.truth[aa,xx,yy],1.,-1.)
            go = torch.nonzero(pick > 0).squeeze(1)
            for start in range(0,len(go),value_batch):
                j = go[start:start+value_batch]
                public = self.quad_base[triple[j]]+pick[j]-1
                values = self.leaf(public,xx[j],yy[j])
                mrow = public*n+xx[j]
                mp = self.strategy(self.menu_regret[mrow], self.menu_fallback)
                mean = (mp*values).sum(1)
                self.menu_delta.index_add_(0,mrow,values-mean[:,None])
                child[j] = mean
                leaf_rows += len(j)
            response_values[rr,aa+1] = child
        response_mean = (response*response_values).sum(1)
        delta = response_values-response_mean[:,None]
        delta[:,1:] *= legal
        self.response_delta.index_add_(0,rrow,delta)
        root_value[active] = response_mean
        roots = root_value.reshape(count,k)
        opening = self.strategy(self.open_regret[h0],self.open_fallback[h0])
        mean = (opening*roots).sum(1)
        self.open_delta.index_add_(0,h0,roots-mean[:,None])
        return dict(deals=count, leaf_rows=leaf_rows, second_nodes=len(rows), value=float(mean.mean()))

    @torch.inference_mode()
    def p2_batch(self,count,value_batch=500000,parent_batch=32768,deals=None):
        h0,h1 = self.deals(count) if deals is None else deals
        k,n = self.k,self.n
        opening = self.strategy(self.open_regret[h0],self.open_fallback[h0])
        c = self.sample(opening)
        frow = c*n+h1
        first = self.strategy(self.first_regret[frow],self.first_fallback[frow])
        fv = torch.zeros_like(first)
        fv[:,0] = torch.where(self.engine.truth[c,h0,h1],-1.,1.)
        legal = self.engine.claim_indices[None] > c[:,None]
        rows,r = torch.nonzero(legal,as_tuple=True)
        cc,x,y = c[rows],h0[rows],h1[rows]
        rrow = self.p2index[cc,r]*n+x
        response = self.strategy(self.response_regret[rrow],self.response_fallback[rrow])
        pick = self.sample(response)
        rv = torch.where(self.engine.truth[r,x,y],1.,-1.)
        active = torch.nonzero(pick > 0).squeeze(1)
        leaf_rows = 0
        for lo in range(0,len(active),parent_batch):
            j = active[lo:lo+parent_batch]
            aa,xx,yy = pick[j]-1,x[j],y[j]
            triple = self.p3index[cc[j],r[j],aa]
            second,index,valid = self.second_strategy(triple,yy)
            values = torch.zeros_like(second)
            values[:,0] = torch.where(self.engine.truth[aa,xx,yy],-1.,1.)
            er,ep = torch.nonzero(valid[:,1:],as_tuple=True)
            ep = ep+1
            for start in range(0,len(er),value_batch):
                rr,pp = er[start:start+value_batch],ep[start:start+value_batch]
                public = self.quad_base[triple[rr]]+pp-1
                mp = self.strategy(self.menu_regret[public*n+xx[rr]],self.menu_fallback)
                option = self.sample(mp)
                values[rr,pp] = -self.leaf(public,xx[rr],yy[rr],option)
                leaf_rows += len(rr)
            mean = (second*values).sum(1)
            self.add_second(self.second_delta,index,valid,values-mean[:,None])
            rv[j] = mean
        fv[rows,r+1] = rv
        mean = (first*fv).sum(1)
        delta = fv-mean[:,None]
        delta[:,1:] *= legal
        self.first_delta.index_add_(0,frow,delta)
        return dict(deals=count,leaf_rows=leaf_rows,second_nodes=len(active),value=float(mean.mean()))

    @torch.inference_mode()
    def update(self,count,microbatches=1,value_batch=500000,parent_batch=32768):
        self.iteration += 1
        torch.cuda.synchronize()
        start = time.perf_counter()
        for name in ('open','response','menu','first','second'):
            getattr(self,name+'_delta').zero_()
        if self.cached_opponent:
            self.refresh_opponent()
        p1 = [self.p1_batch(count,value_batch,parent_batch) for _ in range(microbatches)]
        if self.cached_opponent:
            self.finish_second_average()
        torch.cuda.synchronize()
        split = time.perf_counter()
        for name in ('open','response','menu'):
            getattr(self,name+'_regret').add_(getattr(self,name+'_delta')).clamp_min_(0)
        torch.cuda.synchronize()
        p2start = time.perf_counter()
        p2 = [self.p2_batch(count,value_batch,parent_batch) for _ in range(microbatches)]
        torch.cuda.synchronize()
        p2end = time.perf_counter()
        for name in ('first','second'):
            getattr(self,name+'_regret').add_(getattr(self,name+'_delta')).clamp_min_(0)
        torch.cuda.synchronize()
        end = time.perf_counter()
        return dict(iteration=self.iteration,seconds=end-start,p1_seconds=split-start,
                    p2_seconds=p2end-p2start,apply_seconds=p2start-split+end-p2end,
                    p1_leaf_rows=sum(x['leaf_rows'] for x in p1),p2_leaf_rows=sum(x['leaf_rows'] for x in p2),
                    p1_second_nodes=sum(x['second_nodes'] for x in p1),
                    p2_second_nodes=sum(x['second_nodes'] for x in p2))

    @torch.inference_mode()
    def export_p2(self,path):
        path = Path(path)
        path.mkdir(parents=True,exist_ok=True)
        first = self.strategy(self.first_average,self.first_fallback).reshape(self.k,self.n,self.k+1)
        np.save(path/'p2_first.npy',first.cpu().numpy())
        second = np.lib.format.open_memmap(path/'p2_second_packed.npy',mode='w+',dtype=np.float32,
                                          shape=(self.second_average.numel(),))
        for lo in range(0,len(self.public3),128):
            p = torch.arange(lo,min(lo+128,len(self.public3)),device=self.device).repeat_interleave(self.n)
            h = torch.arange(self.n,device=self.device).repeat(len(p)//self.n)
            width = self.widths[p]
            valid = self.positions[None] < width[:,None]
            idx = self.second_offsets[p,None]+h[:,None]*width[:,None]+self.positions[None]
            idx = torch.where(valid,idx,self.second_offsets[p,None]+h[:,None]*width[:,None])
            probs = self.strategy(self.second_average[idx]*valid,self.second_fallback[idx]*valid)
            second[idx[valid].cpu().numpy()] = probs[valid].cpu().numpy()
        second.flush()
        write_json(path/'complete.json',dict(iteration=self.iteration,k=self.k,n=self.n,
                   format='p2-first-and-packed-second-v1',suffix='B',menu_options=self.menu_options,
                   public_order='lexicographic-triples',action_order='CALL-then-legal-raises'))
