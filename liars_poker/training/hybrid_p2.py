"""GPU tabular CFR+ for P2's first two decisions, with neural play later.

Regrets use sums of external-sampling advantages / total P2 traversals.
Only after collecting the entire iteration do we clip. Average-policy visits
come from P1 traversals: P2's own reach is already in their sampling frequency.
"""
from itertools import combinations
from pathlib import Path
import io
import subprocess
import time
import numpy as np
import torch
from liars_poker.training.frozen_prefix import FrozenMRPrefix


def load_p2_tables(path):
    raw = subprocess.run(['zstd', '-dq', '-c', str(path)], check=True,
                         stdout=subprocess.PIPE).stdout
    payload = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    if isinstance(payload, list): return payload
    if payload['format'] != 'sparse-average-v1': raise ValueError('Unknown P2 table format')
    second = np.load(Path(payload['seed_r'])/'p2_second_packed.npy')
    widths = np.repeat(np.asarray([69-a for c,r,a in combinations(range(69),3)],dtype=np.int64),126)
    starts = np.r_[0,widths.cumsum()[:-1]]
    rows = payload['second_rows'].numpy()
    lengths = widths[rows]
    compact = np.r_[0,lengths.cumsum()[:-1]]
    indices = np.repeat(starts[rows]-compact,lengths)+np.arange(lengths.sum())
    second[indices] = payload['second_values'].numpy()
    return [payload['first'],torch.from_numpy(second)]


def save_p2_tables(path, tables):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(path.suffix + '.tmp')
    with stage.open('wb') as stream:
        proc = subprocess.Popen(['zstd', '-q', '-3', '-T2', '-c'],
                                stdin=subprocess.PIPE, stdout=stream)
        try:
            torch.save(tables, proc.stdin)
            proc.stdin.close()
            if proc.wait(): raise RuntimeError('P2 table compression failed')
        finally:
            if proc.poll() is None: proc.kill(); proc.wait()
    stage.replace(path)


class HybridP2:
    def __init__(self, m, r, hands, deal_pairs, deal_weights, device='cuda'):
        self.prefix = FrozenMRPrefix(m, r, hands, device=device)
        self.seed_r = str(Path(r).resolve())
        self.device = torch.device(device)
        self.seed = self.prefix.tables[2:]
        self.regrets = [v.clone() for v in self.seed]
        self.pending = [torch.zeros_like(v) for v in self.seed]
        self.average = [torch.zeros_like(v) for v in self.seed]
        self.row_seen = [torch.zeros(69*126, dtype=torch.bool, device=device),
                         torch.zeros(52394*126, dtype=torch.bool, device=device)]
        triples = torch.tensor(list(combinations(range(69),3)), device=device)
        self.triple_claims = triples
        self.row_width = self.prefix.widths.repeat_interleave(126)
        self.row_start = (self.prefix.offsets[:,None] +
                          torch.arange(126,device=device)[None]*self.prefix.widths[:,None]).flatten()
        joint = torch.zeros((126,126), dtype=torch.float64, device=device)
        pairs = torch.as_tensor(deal_pairs, dtype=torch.long, device=device)
        joint[pairs[:,0],pairs[:,1]] = torch.as_tensor(deal_weights, device=device)
        opening, response = self.prefix.tables[:2]
        mass1 = opening.double().T @ joint
        mass2 = torch.empty((len(triples),126), device=device, dtype=torch.float64)
        # A single exact reach calculation, never a continuation rollout.
        for at in range(0,len(triples),4096):
            c,r,a = triples[at:at+4096].T
            pi = self.prefix.pairs[c,r]
            own = opening[:,c].T.double()*response[pi,:,a+1].double()
            mass2[at:at+len(c)] = own @ joint
        self.counterfactual_mass = [mass1.float(), mass2.float()]
        self.regrets[0].mul_(mass1.float()[:,:,None].clamp_min(1e-20))
        self.regrets[1].mul_(torch.repeat_interleave(
            mass2.float().flatten().clamp_min(1e-20), self.row_width))
        self.roots = (1,1)
        self.metrics = {}

    @staticmethod
    def handles(depth): return depth in (1,3)

    def keys(self, features, depth):
        p = self.prefix
        hands = p.hand_lookup[(features[:,:6].long()*p.hand_codes).sum(1)]
        claims = features[:,6:75].nonzero(as_tuple=True)[1].reshape(-1,depth)
        root = claims[:,0] if depth==1 else p.triples[claims[:,0],claims[:,1],claims[:,2]]
        return root*126+hands, claims[:,-1]

    def indices(self, keys, last, depth):
        cols = self.prefix.cols[None]
        legal = (cols==0)|(cols>last[:,None]+1)
        if depth==1:
            return keys[:,None]*70+cols, legal
        local = torch.where(cols==0,0,cols-last[:,None]-1).clamp_min(0)
        local = local.minimum(self.row_width[keys,None]-1)
        return self.row_start[keys,None]+local, legal

    def values_strategy(self, features, depth, legal_mask):
        keys,last = self.keys(features,depth)
        idx,legal = self.indices(keys,last,depth)
        values = self.regrets[depth//2].flatten()[idx]*legal
        total = values.sum(1,keepdim=True)
        strategy = torch.where(total>0,values/total.clamp_min(1e-30),
                               legal_mask/ legal_mask.sum(1,keepdim=True))
        return values,strategy

    def begin_iteration(self, roots):
        self.roots = tuple(roots)
        self.metrics = dict(regret_records=[0,0], average_records=[0,0])
        for v in self.pending: v.zero_()

    def add_regrets(self, features, depth, advantage, path_probability):
        keys,last = self.keys(features,depth)
        idx,legal = self.indices(keys,last,depth)
        # First P2 raise is fully expanded, hence the path correction is one
        # here; retain it explicitly so a future sampling change stays valid.
        values = advantage / path_probability[:,None].clamp_min(1e-12)
        self.pending[depth//2].flatten().index_add_(0,idx[legal],values[legal])
        self.metrics['regret_records'][depth//2] += len(keys)

    def add_average(self, features, depth, strategy, weights):
        keys,last = self.keys(features,depth)
        # Identical infosets have identical strategies during this iteration.
        unique,inverse = torch.unique(keys,return_inverse=True)
        sums = torch.zeros(len(unique),device=self.device)
        sums.index_add_(0,inverse,weights/self.roots[0])
        first = torch.full((len(unique),),len(keys),device=self.device,dtype=torch.long)
        first.scatter_reduce_(0,inverse,torch.arange(len(keys),device=self.device),reduce='amin')
        idx,legal = self.indices(unique,last[first],depth)
        values = strategy[first]*sums[:,None]
        self.average[depth//2].flatten().index_add_(0,idx[legal],values[legal])
        self.row_seen[depth//2][unique] = True
        self.metrics['average_records'][depth//2] += len(keys)

    def finish_player(self, player):
        if player!=1: return
        start=time.perf_counter()
        for regret,delta in zip(self.regrets,self.pending):
            if not bool(torch.isfinite(delta).all()): raise FloatingPointError('Nonfinite tabular advantage')
            regret.add_(delta,alpha=1/self.roots[1]).clamp_min_(0)
        self.metrics['average_rows'] = [int(v.sum()) for v in self.row_seen]
        self.metrics['update_seconds'] = time.perf_counter()-start

    def average_tables(self):
        first=self.average[0];total=first.sum(2,keepdim=True)
        out1=torch.where(total>0,first/total.clamp_min(1e-30),self.seed[0])
        # Variable-width packed rows: segment reduction avoids a huge padded table.
        totals=torch.segment_reduce(self.average[1], 'sum', lengths=self.row_width)
        den=torch.repeat_interleave(totals,self.row_width)
        out2=torch.where(den>0,self.average[1]/den.clamp_min(1e-30),self.seed[1])
        return [out1,out2]

    def export(self, directory):
        first=self.average[0];total=first.sum(2,keepdim=True)
        first=torch.where(total>0,first/total.clamp_min(1e-30),self.seed[0])
        rows=self.row_seen[1].nonzero(as_tuple=True)[0]
        widths=self.row_width[rows]
        compact=torch.cat((torch.zeros(1,device=self.device,dtype=torch.long),widths.cumsum(0)[:-1]))
        indices=torch.repeat_interleave(self.row_start[rows]-compact,widths)+torch.arange(int(widths.sum()),device=self.device)
        values=self.average[1][indices]
        total=torch.repeat_interleave(torch.segment_reduce(values,'sum',lengths=widths),widths)
        values=torch.where(total>0,values/total.clamp_min(1e-30),self.seed[1][indices])
        # Unvisited rows are exactly the immutable R06 seed, not zeros. Save it
        # by reference once, rather than repeating ~381 MiB in every snapshot.
        payload=dict(format='sparse-average-v1',seed_r=self.seed_r,first=first.cpu(),
                     second_rows=rows.cpu(),second_values=values.cpu())
        save_p2_tables(Path(directory)/'p2_tables.pt.zst',payload)

    def state_dict(self):
        return dict(version=1,regrets=[v.cpu() for v in self.regrets],
                    average=[v.cpu() for v in self.average],row_seen=[v.cpu() for v in self.row_seen])

    def load_state_dict(self,state):
        if state['version']!=1: raise ValueError('Unknown hybrid state version')
        for name in ('regrets','average','row_seen'):
            for dst,src in zip(getattr(self,name),state[name]): dst.copy_(src)
