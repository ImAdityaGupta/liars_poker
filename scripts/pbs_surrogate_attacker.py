"""Pure D1 against exact opening moments and a cheap fixed suffix model.

This changes the attacker's model, never the independently scored defender.
Only public history and the attacker's own hand influence its action. Opening
moments are E[own realization * action], including the private iterate mixture.
"""
from types import SimpleNamespace
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch


def load_opening_mean(folder):
    """Stream just the verified mean, not the large eight-draw sample banks."""
    import zstandard as zstd
    folder=Path(folder)
    manifest=json.loads((folder.parent/'manifest.json').read_text())
    assert manifest['passed'], 'Opening archive was not verified'
    meta=torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False)
    spec=json.loads((folder/'arrays.json').read_text())['mean']
    mean=torch.empty(spec['shape'],dtype=getattr(torch,spec['dtype']))
    view=memoryview(mean.numpy()).cast('B');at=0;digest=hashlib.sha256()
    with (folder/'mean.zst').open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as reader:
        while at<len(view):
            part=view[at:at+(16<<20)];n=reader.readinto(part)
            if not n:raise EOFError('Opening mean truncated')
            digest.update(part[:n]);at+=n
        if reader.read(1):raise ValueError('Extra opening bytes')
    assert digest.hexdigest()==spec['sha256'], 'Opening mean checksum mismatch'
    return meta['topology'],mean[0],meta


def history_claims(history):
    return [i for i in range(history.bit_length()) if history>>i&1]


class SurrogatePopulation:
    """Exact behavioral model of opening-mixture plus fixed suffix.

    The opening's boundary depends on public history but not on the private
    draw: every draw in a frozen opening uses the same topology. Thus its
    marginalized own realization can be followed by a behavioral suffix.
    """
    def __init__(self,d,t,suffix,seat,topology=None,mean=None):
        assert (topology is None)==(mean is None)
        self.search=SimpleNamespace(d=d,t=t);self.suffix=suffix;self.seat=seat
        self.h=len(d);self.k=t.shape[-1];self.topology=topology;self.mean=mean
        self.reaches={};self.probs={};self.store=None;self.raw={}
        self.seconds=0.;self.network_histories=0;self.exact_histories=0

    def suffix_rows(self,histories):
        needed=list(dict.fromkeys(h for h in histories if h not in self.raw))
        if needed:
            p=self.suffix.tensor_probabilities(needed,self.seat).double()
            p/=p.sum(-1,keepdim=True)
            for h,row in zip(needed,p.cpu().numpy()):self.raw[h]=row
            self.network_histories+=len(needed)

    def describe(self,h):
        if self.topology is None:return None,[],0
        node,path,boundary=self.topology.route(0,h)
        return node,path,boundary

    @torch.no_grad()
    def query(self,histories):
        started=time.perf_counter()
        missing=list(dict.fromkeys(int(h) for h in histories if int(h) not in self.reaches))
        desc={};needed=[]
        for h in missing:
            node,path,boundary=self.describe(h);desc[h]=(node,path,boundary)
            if boundary is None:continue
            current=boundary
            for claim in history_claims(h^boundary):
                if current.bit_count()%2==self.seat:needed.append(current)
                current|=1<<claim
            if h.bit_count()%2==self.seat:needed.append(h)
        self.suffix_rows(needed)
        for h in missing:
            node,path,boundary=desc[h]
            prior=[e for actor,e in path if actor==self.seat]
            reach=np.ones(self.h,np.float64) if not prior else self.mean[prior[-1]].double().numpy().copy()
            pi=np.zeros((self.h,self.k+1),np.float64)
            if boundary is None:
                if h.bit_count()%2==self.seat:
                    ee=self.topology.outgoing(node)
                    mass=self.mean[ee].double().numpy().T.copy()
                    reach=mass.sum(1)
                    pi[:,self.topology.column[ee]]=mass/np.maximum(reach[:,None],1e-300)
                    pi[reach==0,0]=1
                self.exact_histories+=1
            else:
                current=boundary
                for claim in history_claims(h^boundary):
                    if current.bit_count()%2==self.seat:reach*=self.raw[current][:,claim+1]
                    current|=1<<claim
                if h.bit_count()%2==self.seat:pi=self.raw[h].copy()
            self.reaches[h]=reach;self.probs[h]=pi
        self.seconds+=time.perf_counter()-started


class CachedAttack:
    """Freeze existing expensive decisions, with explicit surrogate fallback.

    The database is opened read-only by the runner. This optional ablation is
    distinct from the fresh surrogate and cannot claim free construction cost.
    """
    def __init__(self,fallback,database):
        import sqlite3
        self.fallback=fallback;self.population=fallback.population
        self.db=sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro',uri=True)
        self.cache={};self.hits=0;self.misses=0

    def choices(self,histories):
        import io,zlib
        for h in dict.fromkeys(map(int,histories)):
            if h in self.cache:continue
            row=self.db.execute('SELECT data FROM block_arrays WHERE kind=? AND hid=?',('decision',hex(h))).fetchone()
            if row is None:
                self.cache[h]=self.fallback.choices([h])[0];self.misses+=1
            else:
                with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as z:self.cache[h]=z['a000'].copy()
                self.hits+=1
        return np.stack([self.cache[int(h)] for h in histories])
