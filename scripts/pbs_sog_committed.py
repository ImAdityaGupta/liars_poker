"""Frozen average-policy plans, committed through their solved frontier.

The original SoG re-solving rule/gadget is retained at the first uncovered
decision: solve from just after our last action, before the opponent reply.
Expanded rows are played without re-solving. All hands remain supported.
"""
from collections import OrderedDict
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import zstandard as zstd

from scripts.pbs_sog import PolicyBlock, ResolveSummary, SOGPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine


class MemoryChoiceEngine(FastExplicitChoiceEngine):
    """Identical arithmetic with shorter temporary lifetimes during CFR+."""
    frontier_chunk = 8192

    def update_choice_policy(self):
        for start in range(0, len(self.choice_reg), self.frontier_chunk):
            reg = self.choice_reg[start:start+self.frontier_chunk]
            p = self.choice_p[start:start+self.frontier_chunk]
            mass = reg.sum(1, keepdim=True)
            torch.div(reg, mass.clamp_min(1e-30), out=p)
            p.masked_fill_(~(mass > 0), .5)

    def leaves(self, reaches, seat):
        if not self.updating:
            return super().leaves(reaches, seat)
        if not len(self.tree.boundary):
            return None
        rx, ry = (r[:,self.tree.boundary].reshape(-1,len(self.d)) for r in reaches)
        if seat == 0:
            own = rx if self.tree.actor == 0 else ry
            for start in range(0, len(own), self.frontier_chunk):
                sl = slice(start, start+self.frontier_chunk)
                self.choice_sum[sl].add_((self.counter+1)*own[sl,None]*self.choice_p[sl])
            del own
        value, q = self.leaf_actions(rx, ry, self.choice_p, seat)
        del rx, ry
        if seat == self.tree.actor:
            for start in range(0, len(q), self.frontier_chunk):
                sl = slice(start, start+self.frontier_chunk)
                qs = q[sl]
                scale = qs.abs().amax(1,keepdim=True)
                delta = qs-qs[:,:1]
                advantage = delta-(delta*self.choice_p[sl]).sum(1,keepdim=True)
                advantage = torch.where(advantage.abs()>8*torch.finfo(value.dtype).eps*scale,advantage,0.)
                self.choice_reg[sl].add_(advantage).clamp_min_(0)
                del advantage, scale, delta, qs
            del q
            self.update_choice_policy()
        return value.reshape(self.batch,len(self.tree.boundary),len(self.d))

    def step(self, observer=None):
        self.updating=True
        try:
            tr=self.tree;weight=self.counter+1
            for seat in (0,1):
                roots=self.entered()
                reaches=self.reaches(self.p,*self.ones)
                if seat==0:
                    for s in (0,1):
                        factor=self.gadget_p[:,1,None,:] if self.protected is not None and s!=self.protected else 1.
                        for start in range(0,self.p[s].shape[1],self.frontier_chunk):
                            sl=slice(start,start+self.frontier_chunk)
                            self.sums[s][:,sl].add_(weight*reaches[s][:,tr.parents[s][sl]]*self.p[s][:,sl]*factor)
                    self.gadget_sum.add_(weight*self.gadget_p)
                for s in (0,1):reaches[s].mul_(roots[s][:,None])
                leaves=self.leaves(reaches,seat) if len(tr.boundary) else None
                values,q=self.backup(self.p,reaches,seat,leaves)
                del reaches, leaves
                self.value_sum[seat].add_(weight*values[:,0])
                if self.protected is not None and seat!=self.protected:
                    compat=self.base[self.protected]@(self.d if self.protected==0 else self.d.T)
                    gq=torch.stack((self.optout*compat,values[:,0]),1)
                    gd=gq-gq[:,:1]
                    ga=gd-(gd*self.gadget_p).sum(1,keepdim=True)/self.gadget_p.sum(1,keepdim=True)
                    ga=torch.where(ga.abs()>8*torch.finfo(gq.dtype).eps*gq.abs().amax(1,keepdim=True),ga,0.)
                    self.gadget_reg.add_(ga).clamp_min_(0)
                    total=self.gadget_reg.sum(1,keepdim=True)
                    self.gadget_p.copy_(torch.where(total>0,self.gadget_reg/total.clamp_min(1e-30),.5))
                del values
                delta=q-q[:,tr.anchor[seat]]
                z=q.new_zeros(self.batch,len(tr.decision_nodes[seat]),self.hands[seat])
                z.index_add_(1,tr.decision_parent[seat],delta*self.p[seat])
                del delta
                mass=torch.zeros_like(z);mass.index_add_(1,tr.decision_parent[seat],self.p[seat])
                mean=z/mass.clamp_min(torch.finfo(q.dtype).tiny)
                del mass
                scale=torch.zeros_like(z)
                del z
                for start in range(0,q.shape[1],self.frontier_chunk):
                    sl=slice(start,start+self.frontier_chunk)
                    qc=q[:,sl]
                    scale.scatter_reduce_(1,tr.decision_parent[seat][sl][None,:,None].expand_as(qc),qc.abs(),reduce='amax',include_self=True)
                del qc
                for start in range(0,q.shape[1],self.frontier_chunk):
                    sl=slice(start,start+self.frontier_chunk)
                    a=q[:,sl]-q[:,tr.anchor[seat][sl]]
                    a=a-mean[:,tr.decision_parent[seat][sl]]
                    clipped=torch.where(a.abs()>8*torch.finfo(q.dtype).eps*scale[:,tr.decision_parent[seat][sl]],a,0.)
                    self.reg[seat][:,sl].add_(clipped).clamp_min_(0)
                    del clipped,a
                del scale, q, mean
                self.p[seat].copy_(self.normalize(self.reg[seat],seat))
            self.counter.add_(1)
        finally:
            self.updating=False


class CommittedPlan:
    def __init__(self, tree, history, metrics):
        self.history, self.k = history, tree.k
        self.index = {history | (m << (tree.last + 1)): i for i, m in enumerate(tree.masks)}
        self.actors = tree.actors.cpu()
        self.offsets, self.degrees = tree.offsets.cpu(), tree.degrees.cpu()
        self.columns, self.local = tree.column.cpu(), tree.local.cpu()
        self.metrics = metrics
        self.p, self.own, self.bounds, self.summary_index = [], [], [], []
        inverse = {m: i for i, m in enumerate(tree.masks)}
        boundary = tree.boundary.cpu().tolist()
        self.anchor_nodes = []
        for seat in (0, 1):
            anchors = set()
            for n in boundary:
                if int(self.actors[n]) == seat:
                    m = tree.masks[n]
                    assert m
                    anchors.add(inverse[m ^ (1 << (m.bit_length() - 1))])
                else:
                    anchors.add(n)
            nodes = sorted(anchors)
            self.anchor_nodes.append(nodes)
            self.summary_index.append({history | (tree.masks[n] << (tree.last+1)): j
                                       for j, n in enumerate(nodes)})

    def covers(self, history, seat):
        n = self.index.get(history)
        return n is not None and int(self.actors[n]) == seat and int(self.degrees[n]) > 0

    def block(self, seat):
        return CommittedBlock(self, seat)

    @classmethod
    @torch.no_grad()
    def from_solution(cls, solution):
        e = solution.e
        out = cls(e.tree, solution.history, solution.metrics)
        out.root_own = [v[:,0].cpu().clone() for v in solution.reach]
        for seat in (0, 1):
            out.p.append(solution.p[seat].cpu())
            ids = out.anchor_nodes[seat]
            own = solution.reach[seat][:, ids]
            mass = own @ (e.d if seat == 0 else e.d.T)
            out.bounds.append((solution.br[1-seat][:, ids] / mass.clamp_min(1e-30)).cpu())
            out.own.append(e.d.new_empty((1,0,len(e.d)),device='cpu'))
        return out


class CommittedBlock(PolicyBlock):
    def __init__(self, plan, seat):
        self.plan, self.seat = plan, seat
        self.history, self.k, self.metrics = plan.history, plan.k, plan.metrics

    def covers(self, history):
        return self.plan.covers(history, self.seat)

    def rows(self, history):
        p = self.plan
        n = p.index[history]
        assert self.covers(history), 'Unexpanded frontier has no played action row'
        start, degree = int(p.offsets[n]), int(p.degrees[n])
        rows = p.p[self.seat]
        out = rows.new_zeros(rows.shape[-1], self.k+1)
        out[:, p.columns[start:start+degree]] = rows[0, p.local[start:start+degree]].T
        return out

    def summary(self, history, device):
        p = self.plan
        n = p.summary_index[self.seat][history]
        own=p.root_own[self.seat].to(device).clone()
        prefix=p.history
        for claim in range(prefix.bit_length(),history.bit_length()):
            if history & (1<<claim):
                if int(p.actors[p.index[prefix]])==self.seat:
                    own.mul_(self.rows(prefix)[:,claim+1].to(device)[None])
                prefix|=1<<claim
        own=own/own.sum(-1,keepdim=True).clamp_min(1e-30)
        return ResolveSummary(history, self.seat, own,
                              p.bounds[self.seat][:, n].to(device))


class CommittedPolicy(SOGPolicy):
    @torch.no_grad()
    def block(self, history):
        if self.opening.covers(history):
            return self.opening
        assert history.bit_count() >= 2
        anchor = history ^ (1 << (history.bit_length()-1))
        previous = anchor ^ (1 << (anchor.bit_length()-1))
        parent = self.block(previous)
        if parent.covers(history):
            return parent
        if anchor in self.blocks:
            self.blocks.move_to_end(anchor)
            return self.blocks[anchor]
        summary = parent.summary(anchor, self.search.d.device)
        u = self.search.d.new_full((1, len(self.search.d)), 1/len(self.search.d))
        result = self.search.solve(anchor, u, u, summary=summary)
        block = CommittedPlan.from_solution(result).block(self.seat)
        self.seconds += result.metrics['seconds']
        self.solves += 1
        self.blocks[anchor] = block
        while len(self.blocks) > self.max_blocks:
            self.blocks.popitem(last=False)
        del result
        gc.collect()
        assert block.covers(history)
        return block


@torch.no_grad()
def export_engine(engine, history, metrics):
    """Destructive export after solving; release regrets before inspecting.

Retain BR summaries only at possible handoff anchors, not every node. Process
one value head at a time to fit the largest opening on a single 32-GiB GPU.
"""
    e = engine
    e.close()
    e.reg.clear()
    e.p.clear()
    e.choice_reg = None
    e.choice_p = None
    gc.collect()
    p = e.average()
    e.sums.clear()
    # Normalize the frontier average in-place in bounded chunks. This avoids
    # keeping a second complete [frontier,2,hand] array during inspection.
    cp = e.choice_sum
    for start in range(0, len(cp), 4096):
        z = cp[start:start+4096]
        mass = z.sum(1, keepdim=True)
        z.div_(mass.clamp_min(1e-30))
        z.masked_fill_(~(mass > 0), .5)
    e.choice_average = lambda: cp
    roots = e.entered(average=True)
    reach = e.reaches(p, *roots)
    out = CommittedPlan(e.tree, history, metrics)
    out.root_own = [r.cpu().clone() for r in roots]
    out.p = [v.cpu() for v in p]
    root_br = []
    for seat in (0, 1):
        ids = out.anchor_nodes[seat]
        bound_parts = []
        opponent = 1-seat
        leaves = e.leaves(reach, opponent) if len(e.tree.boundary) else None
        if len(e.tree.boundary) and opponent == e.tree.actor:
            rx, ry = (r[:, e.tree.boundary].reshape(-1, len(e.d)) for r in reach)
            _, q = e.leaf_actions(rx, ry, cp, opponent)
            leaves = q.amax(1).reshape(e.batch, len(e.tree.boundary), len(e.d))
            del rx, ry, q
        br, unused = e.backup(p, reach, opponent, leaves, best_response=True)
        del leaves, unused
        root_br.append(br[:, 0].cpu())
        for start in range(0, len(ids), 4096):
            ii = ids[start:start+4096]
            own = reach[seat][:, ii]
            mass = own @ (e.d if seat == 0 else e.d.T)
            bound_parts.append((br[:, ii] / mass.clamp_min(1e-30)).cpu())
        empty = e.d.new_empty((e.batch, 0, len(e.d)), device='cpu')
        out.own.append(empty)
        out.bounds.append(torch.cat(bound_parts, 1) if bound_parts else empty.clone())
        del br, bound_parts
    joint = ((roots[0] @ e.d) * roots[1]).sum(-1).cpu()
    out.metrics['entered_leaf_game_gap_mean'] = float(
        sum((root_br[1-s] * roots[s].cpu()).sum(-1) for s in (0, 1)) / joint)
    return out


def _array_hash(array):
    return hashlib.sha256(memoryview(array.numpy().reshape(-1)).cast('B')).hexdigest()


def save_plan(folder, plan, identity):
    """Atomic completion marker; float32 tensors are compressed losslessly."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name in ('p', 'own', 'bounds'):
        for seat, value in enumerate(getattr(plan, name)):
            key = f'{name}{seat}'
            value = value.contiguous()
            raw = memoryview(value.numpy().reshape(-1)).cast('B')
            path = folder / f'{key}.zst'
            temp = path.with_suffix('.tmp')
            with temp.open('wb') as f:
                with zstd.ZstdCompressor(level=3, threads=2).stream_writer(f) as writer:
                    for start in range(0, len(raw), 16*2**20):
                        writer.write(raw[start:start+16*2**20])
            temp.replace(path)
            arrays[key] = dict(shape=list(value.shape), dtype=str(value.numpy().dtype),
                               sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                               compressed_bytes=path.stat().st_size)
    metadata = {k: v for k, v in vars(plan).items() if k not in ('p', 'own', 'bounds')}
    tmp = folder / 'metadata.tmp'
    torch.save(metadata, tmp)
    tmp.replace(folder / 'metadata.pt')
    record = dict(identity=identity, arrays=arrays, metrics=plan.metrics,
                  metadata_sha256=hashlib.sha256((folder/'metadata.pt').read_bytes()).hexdigest())
    tmp = folder / 'complete.tmp'
    tmp.write_text(json.dumps(record))
    tmp.replace(folder / 'complete.json')
    # Verify each tensor without constructing a second full plan in GPU memory.
    restored = load_plan(folder, identity)
    for name in ('p', 'own', 'bounds'):
        for aa, bb in zip(getattr(plan, name), getattr(restored, name)):
            assert torch.equal(aa, bb), f'Plan round trip changed {name}'
    return record


def load_plan(folder, identity):
    folder = Path(folder)
    record = json.loads((folder / 'complete.json').read_text())
    if record['identity'] != identity:
        raise ValueError('Saved opening belongs to a different frozen policy')
    raw = (folder / 'metadata.pt').read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['metadata_sha256']:
        raise ValueError('Opening metadata checksum mismatch')
    obj = CommittedPlan.__new__(CommittedPlan)
    obj.__dict__.update(torch.load(folder/'metadata.pt', map_location='cpu', weights_only=False))
    for name in ('p', 'own', 'bounds'):
        values = []
        for seat in (0, 1):
            key = f'{name}{seat}'
            spec = record['arrays'][key]
            array = np.empty(spec['shape'], dtype=spec['dtype'])
            view = memoryview(array.reshape(-1)).cast('B')
            with (folder/f'{key}.zst').open('rb') as f:
                with zstd.ZstdDecompressor().stream_reader(f) as reader:
                    offset = 0
                    while offset < len(view):
                        n = reader.readinto(view[offset:offset+16*2**20])
                        if not n:
                            raise ValueError('Truncated opening array')
                        offset += n
                    if reader.read(1):
                        raise ValueError('Excess opening array data')
            if hashlib.sha256(view).hexdigest() != spec['sha256']:
                raise ValueError('Opening array checksum mismatch')
            values.append(torch.from_numpy(array))
        setattr(obj, name, values)
    return obj
