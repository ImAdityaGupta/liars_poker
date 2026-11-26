"""D1 against retained search blocks, with exact fresh-iterate moments.

Current strategies determine action likelihoods; matching average strategies
update the defender's internal beliefs. Past private draws are sampled in the
attacker model only. Neither scoring hands nor scoring draws enter this service.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import time
import zlib
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range


class BlockQueryStore:
    """Versioned cache with arbitrary-width public-history keys (69 > 63)."""
    def __init__(self,path,identity):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (identity TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS block_arrays (kind TEXT,hid TEXT,data BLOB,PRIMARY KEY(kind,hid))')
        encoded=json.dumps(dict(schema='block-d1-v1',target=identity),sort_keys=True)
        prior=self.db.execute('SELECT identity FROM metadata').fetchone()
        if prior and prior[0]!=encoded:
            self.db.close();raise ValueError('Attacker cache fingerprint mismatch')
        if not prior:self.db.execute('INSERT INTO metadata VALUES (?)',(encoded,));self.db.commit()

    def get(self,kind,hid):
        row=self.db.execute('SELECT data FROM block_arrays WHERE kind=? AND hid=?',(kind,hex(int(hid)))).fetchone()
        if row is None:return None
        with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as f:
            return tuple(f[k].copy() for k in sorted(f.files))

    def put(self,kind,hid,*arrays):
        data=io.BytesIO();np.savez(data,**{f'a{i:03}':np.asarray(a) for i,a in enumerate(arrays)})
        self.db.execute('INSERT OR REPLACE INTO block_arrays VALUES (?,?,?)',
                        (kind,hex(int(hid)),zlib.compress(data.getvalue(),level=1)))

    def commit(self):self.db.commit()
    def close(self):self.db.commit();self.db.close()


def claims(history):
    return [i for i in range(int(history).bit_length()) if int(history) >> i & 1]


def prefix(history, count):
    return sum(1 << i for i in claims(history)[:count])


@dataclass
class Observation:
    # Means are on unique input rows; inverse restores requested multiplicity.
    mean: torch.Tensor
    inverse: torch.Tensor
    sampled: torch.Tensor
    belief: torch.Tensor
    seconds: float
    unique_rows: int


@dataclass
class OpeningBank:
    """Optional shared RAM cache: one mean table and a SMALL bank of draws.

    Keep attacker construction draws here. Scoring draws must be independently
    generated and never supplied to BlockPopulation. No full T-iterate trace.
    """
    mean: torch.Tensor
    sampled: torch.Tensor
    belief: torch.Tensor
    draws: torch.Tensor
    updates: int

    @classmethod
    def build(cls,search,updates,draws,log=None):
        draws=torch.as_tensor(draws).cpu();h=len(search.d)
        x=torch.full((len(draws),h),1/h)
        tree=search.tree(-1,0)
        result=observe_block(search,-1,x,x,updates,draws,range(tree.e),range(tree.e),batch=1,log=log)
        assert result.unique_rows==1
        return cls(result.mean[0],result.sampled,result.belief,draws,updates)

    @property
    def bytes(self):
        return sum(a.numel()*a.element_size() for a in (self.mean,self.sampled,self.belief,self.draws))


@torch.no_grad()
def observe_block(search, last, x, y, updates, draws, moment_edges, sample_edges,
                  batch=1, log=None):
    """Use the actual solver's updates; retain selected rows, never T trees.

    Full iteration integration is independent of which draws are retained for
    later belief transitions. No normalization by internal hand reach is used.
    """
    start = time.perf_counter()
    device = search.d.device
    xy, inverse = torch.unique(torch.cat((x.cpu(), y.cpu()), 1), dim=0, return_inverse=True)
    # Keep first-occurrence order. Sorting PBSs can change GEMM row placement
    # and amplify near-tied regrets; it is unnecessary for deduplication.
    first=torch.full((len(xy),),len(x),dtype=torch.long)
    first.scatter_reduce_(0,inverse,torch.arange(len(x)),reduce='amin')
    order=first.argsort();remap=torch.empty_like(order);remap[order]=torch.arange(len(order))
    xy=xy[order];inverse=remap[inverse]
    h = search.d.shape[0]
    me = torch.as_tensor(moment_edges, device=device, dtype=torch.long)
    se = torch.as_tensor(sample_edges, device=device, dtype=torch.long)
    draws = torch.as_tensor(draws, dtype=torch.long).cpu()
    assert draws.shape == inverse.shape and bool(((draws >= 1) & (draws <= updates)).all())
    sampled = torch.empty(len(x), len(se), h)
    belief = torch.empty_like(sampled)
    means = []
    tree = search.tree(last, 0)
    normalizer = updates * (updates + 1) / 2
    for begin in range(0, len(xy), batch):
        end = min(begin + batch, len(xy))
        xx, yy = xy[begin:end, :h].to(device), xy[begin:end, h:].to(device)
        ids = torch.where((inverse >= begin) & (inverse < end))[0]
        local = inverse[ids] - begin
        wanted = set(draws[ids].tolist()) if len(se) else set()

        def save(it, p, b):
            chosen = torch.where(draws[ids] == it)[0]
            if not len(chosen):
                return
            src = local[chosen].to(device)
            dst = ids[chosen]
            sampled[dst] = p[src[:, None], se[None]].cpu()
            belief[dst] = b[src[:, None], se[None]].cpu()

        if search.terminal(last):
            engine = search._engine(last, 0, len(xx))
            # Terminal run's callback is already selective; observer forces T.
            times = torch.tensor(sorted(wanted or {updates}), device=device)
            engine.run(xx, yy, updates, draws=times, observer=save, values=False, log=log)
            mean = engine.sums[:, me] / normalizer
        elif search.depth(last) > 2:
            engine = search._engine(last, 0, len(xx))
            engine.prepare_graphs(xx, yy)
            engine.reset(xx, yy)
            for it in range(1, updates + 1):
                # Match the deployed run() schedule. The original deterministic
                # half-mixture pilot used refresh1; learned targets may cache
                # their neural residual for several iterations.
                engine.fresh = (it - 1) % engine.refresh == 0
                if engine.graphs and it not in wanted:
                    engine.graphs[engine.fresh].replay()
                else:
                    engine.step((lambda p, b: save(it, p, b)) if it in wanted else None)
                if log and (it == 1 or it % 128 == 0):
                    log(kind='response_integrating', last=last, update=it, updates=updates,
                        unique_rows=len(xy), batch=end-begin)
            mean = engine.sums[0][:, me] / normalizer
        else:
            # Exactly the deployed specialized two-ply engine, including its
            # pre-update sampling phase and raw (not reach-divided) averages.
            search.clear()
            engine = search.engine_type(tree, search.net, len(xx), False, graph=device.type == 'cuda')
            engine.x.copy_(xx); engine.y.copy_(yy)
            engine.draws.fill_(updates); engine.reset(); engine.real_rows=len(xx)
            for it in range(1, updates + 1):
                engine.advance(it)
                if it in wanted:
                    save(it, engine.pack(*engine.iterate), engine.pack(*engine.averages[0]))
            average = engine.pack(*engine.averages[0])
            # A nominal two-ply tree can include an extra forced CALL after
            # the final legal raise. Its own reach is not one: preserve the
            # earlier free action of that player. Each player still has only
            # one FREE decision, so taking these reaches after averaging is
            # exact, including the forced rows.
            ones=xx.new_ones(xx.shape)
            reach=tree.reaches(average,ones,ones)
            own=torch.where((tree.actors[tree.parent[me]]==0)[None,:,None],
                            reach[0][:,tree.parent[me]],reach[1][:,tree.parent[me]])
            mean = average[:, me] * own
        means.append(mean.cpu())
        del mean, engine
        search.clear()
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return Observation(torch.cat(means), inverse, sampled, belief,
                       time.perf_counter()-start, len(xy))


class BlockPopulation:
    """Conditional hidden-state approximation with block-local exact moments.

    A fixed prior draw bank is propagated and weighted separately for every
    defender hand. This first version reports effective support; it does not
    pretend that its finite past-state approximation is exact.
    """
    def __init__(self, search, seat, updates=512, particles=16, seed=161601,
                 batch=1, store=None, log=None, deadline=float('inf'), root_mean=True,opening_bank=None):
        self.search, self.seat, self.updates = search, seat, updates
        self.particles, self.seed, self.batch = particles, seed, batch
        self.h, self.k = len(search.d), search.t.shape[-1]
        self.store, self.log, self.deadline = store, log or (lambda **kw: None), deadline
        x = torch.full((particles, self.h), 1/self.h)
        self.states = {0: (x, x.clone(), torch.ones(particles, self.h, dtype=torch.float64))}
        self.probs, self.reaches, self.ess = {}, {}, {}
        self.observations, self.unique_rows, self.seconds = 0, 0, 0.
        self.root_mean_enabled = root_mean
        self.root_mean = None
        self.sample_cache = {}
        self.node_maps = {}
        self.opening_bank=opening_bank
        if opening_bank is not None:
            assert opening_bank.updates==updates and len(opening_bank.draws)==particles

    def check(self):
        if time.perf_counter() > self.deadline:
            raise TimeoutError('Block responder construction budget exhausted')

    def blockroot(self, history):
        cs = claims(history); used=0; root=0
        while used < len(cs):
            depth = self.search.depth(root.bit_length()-1)
            if len(cs)-used < depth:
                break
            used += depth; root = sum(1 << c for c in cs[:used])
        return root

    def node(self, root, history):
        last = root.bit_length()-1
        tree = self.search.tree(last, 0)
        key = last, tree.depth
        if key not in self.node_maps:
            self.node_maps[key] = {int(m): n for n, m in enumerate(tree.masks)}
        mask = (int(history) ^ int(root)) >> (last+1)
        return tree, self.node_maps[key][mask]

    def path(self, root, history):
        out=[]; current=root
        for c in claims(history ^ root):
            tree,n=self.node(root,current)
            off=int(tree.offsets[n]);degree=int(tree.degrees[n])
            cols=tree.column[off:off+degree].tolist()
            out.append((current.bit_count()%2, off+cols.index(c+1)))
            current |= 1 << c
        return out

    def draw_bank(self, root):
        if root==0 and self.opening_bank is not None:return self.opening_bank.draws
        token=hashlib.sha256(f'{self.seed}:{root}'.encode()).digest()
        rng=np.random.default_rng(int.from_bytes(token[:8], 'little'))
        # Randomized stratification with a random permutation preserves each
        # row's marginal law and avoids locking old/new strata together.
        u=(np.arange(self.particles)+rng.random(self.particles))/self.particles
        rng.shuffle(u)
        weights=np.arange(1,self.updates+1,dtype=float)
        return torch.from_numpy(np.searchsorted(np.cumsum(weights/weights.sum()),u)+1)

    def observe(self, root, moment_edges, sample_edges):
        self.check()
        if root==0 and self.opening_bank is not None:
            b=self.opening_bank
            return Observation(b.mean[moment_edges][None],torch.zeros(self.particles,dtype=torch.long),
                               b.sampled[:,sample_edges],b.belief[:,sample_edges],0.,1)
        x,y,_=self.states[root]
        r=observe_block(self.search,root.bit_length()-1,x,y,self.updates,self.draw_bank(root),
                        moment_edges,sample_edges,batch=self.batch,log=self.log)
        self.observations+=1;self.unique_rows+=r.unique_rows;self.seconds+=r.seconds
        self.log(kind='response_block_done',root=str(root),last=root.bit_length()-1,
                 unique_rows=r.unique_rows,seconds=r.seconds,moment_edges=len(moment_edges),
                 sampled_edges=len(sample_edges))
        return r

    def ensure_states(self, roots):
        missing=[]
        for root in dict.fromkeys(roots):
            if root in self.states:continue
            saved=self.store.get('block_state',root) if self.store else None
            if saved is not None:
                self.states[root]=tuple(torch.from_numpy(a) for a in saved)
            else:missing.append(root)
        if not missing:return
        grouped=defaultdict(list)
        for root in missing:
            parent=prefix(root,root.bit_count()-1)
            grouped[self.blockroot(parent)].append(root)
        self.ensure_states(grouped)
        for parent, children in grouped.items():
            paths={h:self.path(parent,h) for h in children}
            wanted=sorted({e for path in paths.values() for _,e in path})
            cached=self.sample_cache.setdefault(parent,{})
            fresh=[e for e in wanted if e not in cached]
            if fresh:
                obs=self.observe(parent,[],fresh)
                for i,e in enumerate(fresh):cached[e]=(obs.sampled[:,i],obs.belief[:,i])
            for child in children:
                x,y,own=(a.clone() for a in self.states[parent])
                for actor,edge in paths[child]:
                    p,b=cached[edge]
                    # Internal updates use the actual GPU arithmetic and the
                    # matching average belief policy, not the current policy.
                    if actor==0:x=valid_range(x.to(self.search.d.device)*b.to(self.search.d.device)).cpu()
                    else:y=valid_range(y.to(self.search.d.device)*b.to(self.search.d.device)).cpu()
                    if actor==self.seat:own*=p.double()
                own/=own.max().clamp_min(1e-300)
                self.states[child]=x,y,own
                self.ess[child]=(own.sum(0).square()/own.square().sum(0).clamp_min(1e-300)).numpy()
                if self.store:self.store.put('block_state',child,x.numpy(),y.numpy(),own.numpy())
        if self.store:self.store.commit()

    def query(self,histories):
        missing=[]
        for hid in dict.fromkeys(map(int,histories)):
            if hid in self.reaches:continue
            saved=self.store.get('behavior',hid) if self.store else None
            if saved is not None:self.reaches[hid],self.probs[hid]=saved
            else:missing.append(hid)
        grouped=defaultdict(list)
        for hid in missing:grouped[self.blockroot(hid)].append(hid)
        self.ensure_states(grouped)
        for root, hs in grouped.items():
            tree=self.search.tree(root.bit_length()-1,0)
            needs={};edges=set()
            for hid in hs:
                _,node=self.node(root,hid)
                path=self.path(root,hid)
                prior=[e for a,e in path if a==self.seat]
                ownedge=prior[-1] if prior else None
                outgoing=list(range(int(tree.offsets[node]),int(tree.offsets[node]+tree.degrees[node]))) if hid.bit_count()%2==self.seat else []
                needs[hid]=(ownedge,outgoing)
                edges.update(outgoing)
                if ownedge is not None:edges.add(ownedge)
            if root==0 and self.root_mean_enabled:
                if self.root_mean is None:
                    if self.opening_bank is not None:
                        self.root_mean=(range(tree.e),self.opening_bank.mean)
                    else:
                        all_edges=torch.where(tree.actors[tree.parent]==self.seat)[0].tolist()
                        obs=self.observe(root,all_edges,[])
                        assert obs.unique_rows==1
                        self.root_mean=(dict(zip(all_edges,range(len(all_edges)))),obs.mean[0])
                lookup,mean=self.root_mean
                def moments(edge_list):return mean[[lookup[e] for e in edge_list]]
            else:
                ordered=sorted(edges);lookup={e:i for i,e in enumerate(ordered)}
                obs=self.observe(root,ordered,[])
                own=self.states[root][2]
                # Reduce particles before moving the small response matrices.
                mean=(obs.mean[obs.inverse].double()*own[:,None]).mean(0)
                def moments(edge_list):return mean[[lookup[e] for e in edge_list]]
            for hid,(ownedge,outgoing) in needs.items():
                reach=self.states[root][2].mean(0) if ownedge is None else moments([ownedge])[0].double()
                p=torch.zeros(self.h,self.k+1,dtype=torch.float64)
                if outgoing:
                    m=moments(outgoing).double();den=m.sum(0)
                    # Conditional-ratio estimate at finite past-state count;
                    # exactly normalized, not a signed probability estimator.
                    pi=m/den.clamp_min(1e-300)[None]
                    pi[0]+=torch.where(den>0,0.,1.)
                    p[:,tree.column[outgoing].cpu()]=pi.T
                    reach=den
                self.reaches[hid]=reach.numpy();self.probs[hid]=p.numpy()
                if self.store:self.store.put('behavior',hid,self.reaches[hid],self.probs[hid])
        if self.store:self.store.commit()


class BlockD1:
    def __init__(self,population):
        self.population=population;self.cache={};self.q={}

    @torch.no_grad()
    def choices(self,histories):
        pop=self.population
        missing=[h for h in dict.fromkeys(map(int,histories)) if h not in self.cache]
        for h in missing[:]:
            saved=pop.store.get('decision',h) if pop.store else None
            if saved is not None:self.cache[h],self.q[h]=saved;missing.remove(h)
        queries=list(dict.fromkeys(missing+[h|(1<<a) for h in missing for a in range(h.bit_length(),pop.k)]))
        assert all(h.bit_count()%2!=pop.seat for h in missing)
        pop.query(queries)
        d,t=pop.search.d.double(),pop.search.t.double()
        # This service currently targets symmetric showdown specifications.
        # All scores are win probabilities, with exact compatible-deal weights.
        assert d.shape==(pop.h,pop.h)
        for hid in missing:
            last=hid.bit_length()-1
            reach=torch.as_tensor(pop.reaches[hid],device=d.device)
            mass=d*reach[None];mass/=mass.sum(1,keepdim=True).clamp_min(1e-300)
            q=d.new_full((pop.h,pop.k+1),-torch.inf)
            if last>=0:q[:,0]=(mass*(1-t[:,:,last])).sum(1)
            raises=list(range(last+1,pop.k))
            if raises:
                p=torch.as_tensor(np.stack([pop.probs[hid|(1<<a)] for a in raises]),device=d.device)
                payoff=p[:,None,:,0]*t[:,:,raises].permute(2,0,1)
                payoff+=torch.einsum('ayb,xyb->axy',p[:,:,1:],1-t)
                q[:,torch.tensor(raises,device=d.device)+1]=(payoff*mass).sum(2).T
            self.q[hid]=q.cpu().numpy();self.cache[hid]=self.q[hid].argmax(1)
            if pop.store:pop.store.put('decision',hid,self.cache[hid],self.q[hid]);pop.store.commit()
        return np.stack([self.cache[int(h)] for h in histories])
