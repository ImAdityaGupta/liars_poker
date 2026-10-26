"""Exact GPU lookup of M's first two P1 decisions and R's first two P2 decisions."""
from itertools import combinations
from pathlib import Path
import hashlib
import numpy as np
import torch


def load_p1_prefix(path, device):
    compressed=Path(path)/'p1_tables.pt.zst'
    if compressed.exists():
        import io, subprocess
        raw=subprocess.run(['zstd','-dq','-c',str(compressed)],check=True,stdout=subprocess.PIPE).stdout
        tables=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        return [compressed],[v.to(device) for v in tables]
    files=[Path(path)/n for n in ('opening.npy','response.npy')]
    return files,[torch.as_tensor(np.load(p),device=device) for p in files]

class FrozenMRPrefix:
    depth = 4

    @staticmethod
    def is_fixed(depth):
        return depth < 4

    @staticmethod
    def learned_decision_index(depth):
        return depth // 2 - 2

    def __init__(self, m_path, r_path, hand_counts, device='cuda'):
        self.device = torch.device(device)
        self.files,self.tables = load_p1_prefix(m_path,device)
        compressed = Path(r_path)/'p2_tables.pt.zst'
        if compressed.exists():
            from liars_poker.training.hybrid_p2 import load_p2_tables
            self.files.append(compressed)
            self.tables += [v.to(device) for v in load_p2_tables(compressed)]
        else:
            p2_files = [Path(r_path)/n for n in ('p2_first.npy', 'p2_second_packed.npy')]
            self.files += p2_files
            self.tables += [torch.as_tensor(np.load(p), device=device) for p in p2_files]
        self.hand_codes = torch.tensor([5**i for i in range(6)], device=device)
        self.hand_lookup = torch.full((5**6,), -1, device=device, dtype=torch.long)
        counts = torch.as_tensor(hand_counts, device=device)
        self.hand_lookup[(counts*self.hand_codes).sum(1).long()] = torch.arange(len(counts), device=device)
        pairs = torch.tensor(list(combinations(range(69), 2)), device=device)
        triples = torch.tensor(list(combinations(range(69), 3)), device=device)
        self.pairs = torch.full((69,69), -1, device=device, dtype=torch.long)
        self.pairs[pairs[:,0],pairs[:,1]] = torch.arange(len(pairs),device=device)
        self.triples = torch.full((69,69,69), -1, device=device, dtype=torch.long)
        self.triples[triples[:,0],triples[:,1],triples[:,2]] = torch.arange(len(triples),device=device)
        self.widths = 69-triples[:,2]
        self.offsets = torch.cat((torch.zeros(1,device=device,dtype=torch.long),
                                  (126*self.widths).cumsum(0)))[:-1]
        self.cols = torch.arange(70,device=device)
        assert self.tables[0].shape == (126,69)
        assert self.tables[1].shape == (2346,126,70)
        assert self.tables[2].shape == (69,126,70)
        assert self.tables[3].numel() == int((126*self.widths).sum())

    def manifest(self):
        result = []
        for path in self.files:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024**2), b''): digest.update(block)
            result.append(dict(path=str(path.resolve()), sha256=digest.hexdigest()))
        return result

    def probs(self, features, depth):
        hand = self.hand_lookup[(features[:,:6].long()*self.hand_codes).sum(1)]
        return self.probs_ids(features[:,6:], hand, depth)

    def probs_ids(self, history, hand, depth):
        if depth == 0:
            return torch.cat((torch.zeros((len(hand),1),device=self.device),self.tables[0][hand]),1)
        claims = history.nonzero(as_tuple=True)[1].reshape(-1,depth)
        if depth == 1: return self.tables[2][claims[:,0],hand]
        if depth == 2: return self.tables[1][self.pairs[claims[:,0],claims[:,1]],hand]
        if depth != 3: raise ValueError('Prefix supports only depths 0..3')
        p = self.triples[claims[:,0],claims[:,1],claims[:,2]]
        width = self.widths[p]
        # Map global action columns directly into the packed legal row.
        local = self.cols[None]-claims[:,-1,None]-1
        local[:,0] = 0
        valid = (local>=0)&(local<width[:,None])&((self.cols[None]==0)|(self.cols[None]>claims[:,-1,None]+1))
        idx = self.offsets[p,None]+hand[:,None]*width[:,None]+local.clamp_min(0).minimum(width[:,None]-1)
        return self.tables[3][idx]*valid


class FrozenMPrefix:
    """Only P1's first two decisions are fixed; all P2 decisions are learned."""
    depth = 3

    def __init__(self, m_path, hand_counts, device='cuda'):
        self.device = torch.device(device)
        self.files,self.tables = load_p1_prefix(m_path,device)
        self.hand_codes = torch.tensor([5**i for i in range(6)], device=device)
        self.hand_lookup = torch.full((5**6,), -1, device=device, dtype=torch.long)
        counts = torch.as_tensor(hand_counts, device=device)
        self.hand_lookup[(counts*self.hand_codes).sum(1).long()] = torch.arange(len(counts), device=device)
        pairs = torch.tensor(list(combinations(range(69), 2)), device=device)
        self.pairs = torch.full((69,69), -1, device=device, dtype=torch.long)
        self.pairs[pairs[:,0],pairs[:,1]] = torch.arange(len(pairs), device=device)
        assert self.tables[0].shape == (126,69)
        assert self.tables[1].shape == (2346,126,70)

    manifest = FrozenMRPrefix.manifest
    probs = FrozenMRPrefix.probs

    @staticmethod
    def is_fixed(depth):
        return depth in (0, 2)

    @staticmethod
    def learned_decision_index(depth):
        return depth // 2 - (2 if depth % 2 == 0 else 0)

    def probs_ids(self, history, hand, depth):
        if depth == 0:
            return torch.cat((torch.zeros((len(hand),1),device=self.device),self.tables[0][hand]),1)
        if depth != 2:
            raise ValueError('Only P1 decisions at depths 0 and 2 are fixed')
        claims = history.nonzero(as_tuple=True)[1].reshape(-1,2)
        return self.tables[1][self.pairs[claims[:,0],claims[:,1]],hand]
