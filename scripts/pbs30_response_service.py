"""D1 queries with exact fresh-iterate integration and conditional past samples.

At fixed numerical settings, earlier private choices are still sampled;
the next private CFR iterate is summed exactly. First-block posterior proposals
use all opening iterates and importance weights, never a scored game's seed.
"""
from collections import OrderedDict
import hashlib
import io
import json
import os
import sqlite3
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_evaluation import Population, parent


class QueryStore:
    """Versioned, transactional, losslessly compressed query/state cache."""
    def __init__(self, path, identity):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS metadata (identity TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS arrays (kind TEXT, hid INTEGER, data BLOB, PRIMARY KEY(kind,hid))')
        encoded = json.dumps(identity, sort_keys=True)
        prior = self.db.execute('SELECT identity FROM metadata').fetchone()
        if prior and prior[0] != encoded:
            self.db.close()
            raise ValueError('Attacker cache fingerprint mismatch')
        if not prior:
            self.db.execute('INSERT INTO metadata VALUES (?)', (encoded,))
            self.db.commit()

    def get(self, kind, hid):
        row = self.db.execute('SELECT data FROM arrays WHERE kind=? AND hid=?', (kind, int(hid))).fetchone()
        if row is None:
            return None
        with np.load(io.BytesIO(zlib.decompress(row[0])), allow_pickle=False) as f:
            return tuple(f[key].copy() for key in sorted(f.files))

    def put(self, kind, hid, *arrays):
        buffer = io.BytesIO()
        np.savez(buffer, **{f'a{i:03}': np.asarray(a) for i, a in enumerate(arrays)})
        self.db.execute('INSERT OR REPLACE INTO arrays VALUES (?,?,?)',
                        (kind, int(hid), zlib.compress(buffer.getvalue(), level=1)))

    def commit(self):
        self.db.commit()

    def close(self):
        self.db.commit()
        self.db.close()


def model_fingerprint(search):
    digest = hashlib.sha256()
    for name, tensor in sorted(search.net.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if hasattr(search, 'recipe'):
        digest.update(json.dumps(search.recipe, sort_keys=True).encode())
    digest.update(search.d.cpu().numpy().tobytes())
    digest.update(search.t.cpu().numpy().tobytes())
    return digest.hexdigest()


class MeanEngine:
    """Same CFR+ iterates; sum only the responding player's action rows.

    Depth two has one non-forced decision per player. Raw linear averaging is
    the exact fresh hidden-iterate marginal, including zero-own-reach hands.
    There is no third reach propagation or unused target/sample accumulation.
    """
    @torch.no_grad()
    def __init__(self, tree, net, batch, seat, graph=True, capture_stream=None):
        self.tree, self.net = tree, net
        self.x = tree.d.new_full((batch, tree.h), 1/tree.h)
        self.y = self.x.clone()
        self.p = tree.uniform.expand(batch, -1, -1).clone()
        self.reg = torch.zeros_like(self.p)
        self.ix = (tree.actors[tree.parent] == seat).nonzero().flatten()
        self.avg = self.p[:, self.ix].clone().zero_()
        self.counter = tree.d.new_zeros(())
        self.masks = [(tree.actors[tree.parent] == s).nonzero().flatten() for s in (0, 1)]
        self.graph = None
        if graph and tree.device.type == 'cuda':
            stream = capture_stream if capture_stream is not None else torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.reset()
            self.graph = torch.cuda.CUDAGraph()
            # Keep BLAS capture workspaces private when independent graph
            # engines are replayed concurrently.
            self.capture_stream = stream
            with torch.cuda.graph(self.graph, stream=stream):
                self.step()
            self.reset()

    def reset(self):
        self.p.copy_(self.tree.uniform)
        self.reg.zero_()
        self.avg.zero_()
        self.counter.zero_()

    def step(self):
        tree = self.tree
        model = self.net if len(tree.boundary) else None
        for s in (0, 1):
            reaches = tree.reaches(self.p, self.x, self.y)
            value, q = tree.backup(self.p, reaches, model=model)
            ix = self.masks[s]
            regret_q = tree.regret_q(q[s]) if hasattr(tree, 'regret_q') else q[s]
            self.reg[:, ix] = (self.reg[:, ix]+regret_q[:, ix]-value[s][:, tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)
        self.avg.add_(self.counter*self.p[:, self.ix])

    @torch.no_grad()
    def run(self, x, y, updates):
        n = len(x)
        self.x[:n].copy_(x)
        self.y[:n].copy_(y)
        self.x[n:].copy_(x[-1:])
        self.y[n:].copy_(y[-1:])
        self.reset()
        for _ in range(updates):
            if self.graph:
                self.graph.replay()
            else:
                self.step()
        return self.avg[:n].clone()/(updates*(updates+1)/2)


class MeanSearch:
    def __init__(self, search, cache_engines=3, streams=1):
        self.search = search
        self.engines = OrderedDict()
        self.cache_engines = max(cache_engines, streams)
        self.streams = [torch.cuda.Stream() for _ in range(streams)] if streams > 1 and search.d.device.type == 'cuda' else []
        # One fixed capture stream per execution slot. Cached tree shapes may
        # share a slot's BLAS scratch, but are never executed simultaneously.
        # Do not allocate a new capture stream per shape: CUDA's stream pool
        # can wrap and alias scratch between concurrently active slots.
        self.capture_streams = self.streams
        if self.streams:
            assert search.canonical_batch is not None, 'Concurrent query engines require canonical numerical batches'
        self.rows = self.unique_rows = self.captures = 0
        self.seconds = self.capture_seconds = 0.
        self.cuda_intervals = []

    def edges(self, last, seat):
        tree = self.search.tree(last, 0)
        return (tree.actors[tree.parent] == seat).nonzero().flatten()

    @torch.no_grad()
    def solve(self, last, x, y, updates, seat):
        started = time.perf_counter()
        interval = None
        if self.search.d.device.type == 'cuda':
            interval = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            interval[0].record()
        self.rows += len(x)
        tree = self.search.tree(last, 0)
        # Always deduplicate exact states, without ever materializing T traces.
        unique, inverse = torch.unique(torch.cat((x, y), 1), dim=0, return_inverse=True)
        self.unique_rows += len(unique)
        chunk = self.search.batch(last, 0)
        pieces = []
        if self.streams:
            count = min(len(self.streams), (len(unique)+chunk-1)//chunk)
            default = torch.cuda.current_stream()
            # Capture all independent workspaces before running any of them.
            for slot in range(count):
                key = (last, seat, chunk, slot)
                if key in self.engines:
                    self.engines.move_to_end(key)
                if key not in self.engines:
                    while len(self.engines) >= self.cache_engines:
                        self.engines.popitem(last=False)
                    start = time.perf_counter()
                    self.engines[key] = MeanEngine(tree, self.search.net, chunk, seat, self.search.graph,
                                                   capture_stream=self.capture_streams[slot])
                    self.captures += 1
                    self.capture_seconds += time.perf_counter()-start
            for stream in self.streams[:count]:
                stream.wait_stream(default)
        for begin in range(0, len(unique), chunk):
            u = unique[begin:begin+chunk]
            b = self.search.canonical_batch or (1 << (len(u)-1).bit_length())
            if self.streams:
                slot = (begin//chunk) % count
                key = (last, seat, b, slot)
                engine = self.engines.pop(key)
                self.engines[key] = engine
                with torch.cuda.stream(self.streams[slot]):
                    pieces.append(engine.run(u[:, :tree.h], u[:, tree.h:], updates))
                continue
            key = (last, seat, b)
            if key not in self.engines:
                while len(self.engines) >= self.cache_engines:
                    self.engines.popitem(last=False)
                start = time.perf_counter()
                self.engines[key] = MeanEngine(tree, self.search.net, b, seat, self.search.graph)
                self.captures += 1
                self.capture_seconds += time.perf_counter()-start
            engine = self.engines.pop(key)
            self.engines[key] = engine
            pieces.append(engine.run(u[:, :tree.h], u[:, tree.h:], updates))
        if self.streams:
            for stream in self.streams[:count]:
                torch.cuda.current_stream().wait_stream(stream)
            # Graphs are evicted between calls. Finish their side-stream work
            # before releasing graph-owned workspaces or returning temporary
            # tensors to another stream's allocator. The caller consumes these
            # results on CPU anyway; concurrency within this solve is retained.
            torch.cuda.current_stream().synchronize()
        result = torch.cat(pieces)[inverse]
        if interval is not None:
            interval[1].record()
            self.cuda_intervals.append(interval)
        self.seconds += time.perf_counter()-started
        return result

    def gpu_seconds(self):
        # Call only after the caller's normal completion synchronization.
        return sum(a.elapsed_time(b) for a, b in self.cuda_intervals)/1000


def opening_proposal(deal, likelihood, weights):
    """Mixture over every supported attacker hand's exact iterate posterior.

    likelihood [T,H_defender]. Returned q has support for all compatible hands;
    it does not condition on the actual opponent action likelihood.
    """
    reach = weights @ likelihood
    z = deal @ reach
    supported = z > 0
    marginal = likelihood @ deal.T
    posterior = weights[:, None]*marginal[:, supported]/z[supported][None]
    q = posterior.mean(1) if bool(supported.any()) else weights.copy()
    q /= q.sum()
    return q, reach, z


class IntegratedPopulation(Population):
    def __init__(self, search, seat, updates=512, particles=32, seed=4107,
                 deadline=float('inf'), log=None, store=None, conditional=True, enumerate_opening=False,
                 calibrate=False, query_streams=None):
        super().__init__(search, seat, updates, particles, seed, deadline, log)
        self.store, self.conditional = store, conditional
        self.enumerate_opening = enumerate_opening
        self.calibrate = calibrate
        if enumerate_opening:
            assert particles == updates
        if query_streams is None:
            # Concurrent graph replay passed fixed-shape equivalence checks,
            # but failed the mixed-shape whole-game stress test. Keep it opt-in
            # until that graph/workspace lifetime issue has a validated repair.
            query_streams = 1
        self.mean_search = MeanSearch(search, streams=query_streams)
        self.opening = None
        self.exact_reach = {0: np.ones(self.h)}
        self.moments = {}
        self.calibrated_moments = {}
        self.conditional_draws = {}
        self.ess = {}
        self.weights = np.arange(1, updates+1, dtype=np.float64)/(updates*(updates+1)/2)

    def update_belief(self, prior, likelihood):
        # Match the deployed defender's DEVICE and arithmetic, not merely the
        # algebra. Tiny CPU/GPU normalization differences can amplify in CFR.
        device = self.search.d.device
        return valid_range(prior.to(device)*likelihood.to(device)).cpu()

    def opening_trace(self):
        if self.opening is None:
            saved = self.store.get('opening', 0) if self.store else None
            if saved is not None:
                self.opening = torch.from_numpy(saved[0])
            else:
                root = self.search.d.new_full((1, self.h), 1/self.h)
                self.opening = self.search.solve(-1, 0, root, root, self.updates, values=False, trace=True)['trace'].cpu()
                if self.store:
                    self.store.put('opening', 0, self.opening.numpy())
                    self.store.commit()
        return self.opening

    def opening_edge(self, history, col):
        tree = self.search.tree(-1, 0)
        node = 0 if history == 0 else tree.masks.index(history)
        off, degree = int(tree.offsets[node]), int(tree.degrees[node])
        return off+int((tree.column[off:off+degree] == col).nonzero()[0])

    def block_batch(self, roots):
        roots = list(dict.fromkeys(roots))
        if 0 in roots and 0 not in self.blocks:
            draws = np.random.default_rng(self.seed).choice(self.updates, size=self.particles, p=self.weights)
            p = self.opening_trace()[draws].clone()
            self.blocks[0] = p
            self.bytes += p.numel()*p.element_size()
            self.solved += 1
        super().block_batch([h for h in roots if h != 0])

    def conditional_state(self, hid):
        """Exact opening prior, conditional stratified importance sampling.

        Seat0 conditions at its first action; seat1 at its first reply. Weights
        retain each defender hand separately. No internal opponent likelihood
        is multiplied into these weights.
        """
        opening = self.opening_trace()
        if self.seat == 0:
            c = hid.bit_length()
            edge = self.opening_edge(0, c)
        else:
            c = parent(hid).bit_length()
            edge = self.opening_edge(1 << (c-1), hid.bit_length())
        likelihood = opening[:, edge].double().numpy()
        q, reach, _ = opening_proposal(self.search.d.cpu().double().numpy(), likelihood, self.weights)
        # Randomized stratification is unbiased, shares past samples across
        # candidate raises, and does not discard rare supported hand states.
        rng = np.random.default_rng(self.seed+1000003*hid)
        u = (np.arange(self.particles)+rng.random(self.particles))/self.particles
        draws = np.minimum(np.searchsorted(np.cumsum(q), u), self.updates-1)
        own = likelihood[draws]*(self.weights[draws]/q[draws])[:, None]
        support = np.flatnonzero(q > 0)
        if len(support) <= self.particles:
            # Enumerate sparse posterior support exactly at no extra solve cost.
            draws = np.resize(support, self.particles)
            multiplicities = np.bincount(draws, minlength=self.updates)
            own = likelihood[draws]*(self.weights[draws]*self.particles/multiplicities[draws])[:, None]
        if self.enumerate_opening:
            draws = np.arange(self.updates)
            own = likelihood*(self.weights*self.updates)[:, None]
        p = opening[draws]
        root = torch.full((self.particles, self.h), 1/self.h)
        x = self.update_belief(root, p[:, self.opening_edge(0, c)])
        y = root.clone()
        if self.seat == 1:
            y = self.update_belief(y, p[:, edge])
        self.conditional_draws[hid] = draws
        self.exact_reach[hid] = reach
        self.ess[hid] = own.sum(0)**2/np.maximum((own**2).sum(0), 1e-300)
        return x, y, torch.from_numpy(own)

    def _load_state(self, hid):
        if hid in self.states:
            return True
        saved = self.store.get('state', hid) if self.store else None
        if saved is None:
            return False
        self.states[hid] = tuple(torch.from_numpy(a) for a in saved[:3])
        if len(saved) == 4:
            self.exact_reach[hid] = saved[3]
        return True

    def node_policy(self, hid):
        if self.conditional and self.seat == 0 and hid.bit_count() == 1:
            # Each observed opening has a different posterior population.
            if hid not in self.conditional_draws:
                self.conditional_state(hid)  # deterministic reconstruction
            tree, node = self.node(hid)
            off, degree = int(tree.offsets[node]), int(tree.degrees[node])
            return self.opening_trace()[self.conditional_draws[hid], off:off+degree], tree.column[off:off+degree].cpu()
        return super().node_policy(hid)

    def ensure_states(self, histories):
        required = set(histories)
        for hid in list(required):
            while hid:
                hid = parent(hid)
                required.add(hid)
        for depth in range(max((h.bit_count() for h in required), default=0)+1):
            new = [h for h in sorted(required) if h.bit_count() == depth and not self._load_state(h)]
            special = self.conditional and depth == self.seat+1
            ordinary = [] if special else new
            roots = [self.blockroot(parent(h)) for h in ordinary
                     if not (self.conditional and self.seat == 0 and parent(h).bit_count() == 1)]
            self.block_batch(roots)
            for hid in new:
                if special:
                    self.states[hid] = self.conditional_state(hid)
                else:
                    prev = parent(hid)
                    pi, cols = self.node_policy(prev)
                    selected = pi[:, int((cols == hid.bit_length()).nonzero()[0])]
                    x, y, own = self.states[prev]
                    actor = prev.bit_count() % 2
                    xx = self.update_belief(x, selected) if actor == 0 else x
                    yy = self.update_belief(y, selected) if actor == 1 else y
                    oo = own*selected.double() if actor == self.seat else own
                    self.states[hid] = xx, yy, oo
                    if actor != self.seat and prev in self.exact_reach:
                        self.exact_reach[hid] = self.exact_reach[prev]
                if self.store:
                    arrays = [a.numpy() for a in self.states[hid]]
                    if hid in self.exact_reach:
                        arrays.append(self.exact_reach[hid])
                    self.store.put('state', hid, *arrays)
                self.check()
        if self.store:
            self.store.commit()

    def reach(self, hid):
        return self.exact_reach.get(hid, self.states[hid][2].mean(0).numpy())

    @torch.no_grad()
    def predict(self, histories):
        histories = list(dict.fromkeys(histories))
        assert all(h.bit_count() % 2 == self.seat for h in histories)
        missing = []
        for hid in histories:
            if hid in self.moments:
                continue
            saved = self.store.get('moment', hid) if self.store else None
            if saved is not None:
                self.moments[hid] = saved[0]
            else:
                missing.append(hid)
        self.ensure_states([h for h in missing if h.bit_count() >= 2])
        # Opening responses use ALL iterates; no inherited uncertainty exists.
        opening = [h for h in missing if h.bit_count() < 2]
        if opening:
            trace = self.opening_trace().double()
            avg = (trace*torch.from_numpy(self.weights)[:, None, None]).sum(0)
            for hid in opening:
                tree, node = self.node(hid)
                off, degree = int(tree.offsets[node]), int(tree.degrees[node])
                out = np.zeros((self.h, self.k+1))
                out[:, tree.column[off:off+degree].cpu().numpy()] = avg[off:off+degree].T.numpy()
                self.moments[hid] = out
                self.calibrated_moments[hid] = out
        remaining = [h for h in missing if h not in self.moments]
        for last in sorted({self.blockroot(h).bit_length()-1 for h in remaining}):
            group = [h for h in remaining if self.blockroot(h).bit_length()-1 == last]
            self.check()
            tree = self.search.tree(last, 0)
            edges = self.mean_search.edges(last, self.seat)
            edge_lookup = {int(e): i for i, e in enumerate(edges.cpu())}
            roots = list(dict.fromkeys(self.blockroot(h) for h in group))
            # Build each incoming state once even if multiple response nodes
            # inside its block are queried.
            xs = torch.cat([self.states[r][0] for r in roots]).to(self.search.d.device)
            ys = torch.cat([self.states[r][1] for r in roots]).to(xs.device)
            live = torch.cat([self.states[r][2].any(1) for r in roots])
            ids = live.nonzero().flatten().to(xs.device)
            self.requested_particles += len(xs)
            self.skipped_particles += len(xs)-len(ids)
            ps = xs.new_zeros((len(xs), len(edges), self.h))
            if last == self.k-1:
                ps[:] = 1
            elif len(ids):
                ps[ids] = self.mean_search.solve(last, xs[ids], ys[ids], self.updates, self.seat)
            for hid in group:
                _, node = self.node(hid)
                off, degree = int(tree.offsets[node]), int(tree.degrees[node])
                indices = [edge_lookup[e] for e in range(off, off+degree)]
                start = roots.index(self.blockroot(hid))*self.particles
                pi = ps[start:start+self.particles, indices].double()
                own = self.states[hid][2].to(xs.device)
                moment = (pi*own[:, None]).mean(0)
                calibrated = moment.clone()
                if hid in self.exact_reach:
                    exact = torch.as_tensor(self.exact_reach[hid], device=xs.device)
                    sampled_mass = own.mean(0)
                    calibrated *= exact[None]/sampled_mass.clamp_min(1e-300)[None]
                    # Explicit fallback only for a hand absent in this sample.
                    call = (tree.column[off:off+degree] == 0).nonzero().flatten()
                    if len(call):
                        calibrated[call[0]] += torch.where(sampled_mass > 0, 0., exact)
                # Control variate: the exact reach makes the probability-one
                # CALL baseline noiseless at the first response family.
                if hid in self.exact_reach:
                    cols = tree.column[off:off+degree]
                    call = (cols == 0).nonzero().flatten()
                    if len(call):
                        moment[call[0]] += torch.as_tensor(self.exact_reach[hid], device=xs.device)-own.mean(0)
                out = np.zeros((self.h, self.k+1))
                out[:, tree.column[off:off+degree].cpu().numpy()] = moment.T.cpu().numpy()
                calibrated_out = np.zeros_like(out)
                calibrated_out[:, tree.column[off:off+degree].cpu().numpy()] = calibrated.T.cpu().numpy()
                self.calibrated_moments[hid] = calibrated_out
                self.moments[hid] = calibrated_out if self.calibrate else out
                if self.store:
                    self.store.put('moment', hid, self.moments[hid])
            if self.store:
                self.store.commit()
            self.log(kind='integrated_queries', defender=self.seat, last=last, histories=len(group),
                     requested_particles=self.requested_particles, unique_mean_rows=self.mean_search.unique_rows)
        for hid in opening:
            if self.store:
                self.store.put('moment', hid, self.moments[hid])
        if self.store:
            self.store.commit()
        # moments are unnormalized, potentially signed control-variate
        # estimates, NOT probability policies to sample as actual play.


class IntegratedD1:
    def __init__(self, population):
        self.population = population
        self.cache, self.q = {}, {}
        self.d = population.search.d.double()
        self.truth = population.search.t.double()

    @torch.no_grad()
    def choices(self, histories):
        histories = [int(h) for h in histories]
        pop = self.population
        missing = []
        for hid in dict.fromkeys(histories):
            if hid in self.cache:
                continue
            saved = pop.store.get('decision', hid) if pop.store else None
            if saved is not None:
                self.cache[hid], self.q[hid] = saved
            else:
                missing.append(hid)
        if missing:
            assert all(h.bit_count() % 2 != pop.seat for h in missing)
            pop.ensure_states(missing)
            queries = list(dict.fromkeys(h | (1 << a) for h in missing for a in range(h.bit_length(), pop.k)))
            pop.predict(queries)
            # Contract on GPU across both private-hand axes and legal raises.
            for hid in missing:
                last = hid.bit_length()-1
                reach = torch.as_tensor(pop.reach(hid), device=self.d.device)
                denom = (self.d*reach[None]).sum(1).clamp_min(1e-300)
                q = self.d.new_full((pop.h, pop.k+1), -float('inf'))
                if last >= 0:
                    q[:, 0] = (self.d*reach[None]*(1-self.truth[:, :, last])).sum(1)/denom
                raises = list(range(last+1, pop.k))
                if raises:
                    moments = torch.as_tensor(np.stack([pop.moments[hid | (1 << a)] for a in raises]), device=self.d.device)
                    payoff = moments[:, None, :, 0]*self.truth[:, :, raises].permute(2, 0, 1)
                    payoff += torch.einsum('ayb,xyb->axy', moments[:, :, 1:], 1-self.truth)
                    q[:, torch.as_tensor(raises, device=self.d.device)+1] = (payoff*self.d).sum(2).T/denom[:, None]
                self.q[hid] = q.cpu().numpy()
                self.cache[hid] = self.q[hid].argmax(1)
                if pop.store:
                    pop.store.put('decision', hid, self.cache[hid], self.q[hid])
                    pop.store.commit()
        return np.stack([self.cache[h] for h in histories])


def make_attacker(search, seat, updates=512, particles=64, seed=4107, path=None,
                  deadline=float('inf'), log=None, conditional=True, calibrate=False):
    if search.d.device.type == 'cuda' and (
            not torch.are_deterministic_algorithms_enabled() or search.canonical_batch is None):
        raise ValueError('GPU response service requires deterministic algorithms and canonical_batch for both play and queries')
    identity = dict(version=4, model=model_fingerprint(search), seat=seat, updates=updates,
                    particles=particles, seed=seed, conditional=conditional,
                    calibrate=calibrate,
                    leaf_budget=search.leaf_budget, max_batch=search.max_batch,
                    canonical_batch=search.canonical_batch,
                    precision=torch.get_float32_matmul_precision(), graph=search.graph,
                    deterministic=torch.are_deterministic_algorithms_enabled(),
                    inference_chunk=getattr(search.net, 'chunk', None),
                    torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    device=torch.cuda.get_device_name(search.d.device) if search.d.device.type == 'cuda' else 'cpu',
                    cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    store = QueryStore(path, identity) if path else None
    pop = IntegratedPopulation(search, seat, updates, particles, seed, deadline, log, store, conditional,
                               calibrate=calibrate)
    return IntegratedD1(pop)
