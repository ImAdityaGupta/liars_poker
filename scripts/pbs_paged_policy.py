"""Random-access played averages for a uniform-six opening.

One compressed page per first-two-claim history, not a giant Python history
dictionary. Combinatorial indexing recovers action-row offsets analytically.
Policy rows and handoff bounds are stored separately from training state.
"""
from collections import OrderedDict
from math import comb
from pathlib import Path
import hashlib
import json
import os
import struct
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import atomic,sha
from scripts.pbs_regularized_gadget import RegularizedSummary


def claims(mask):
    out=[]
    while mask:
        bit=mask&-mask;out.append(bit.bit_length()-1);mask^=bit
    return out


def rank(mask):return sum(comb(c,i+1) for i,c in enumerate(claims(mask)))


def row_location(k,last,local_mask,depth=4):
    """Return actor, local edge start, legal columns; no tree allocation."""
    n=k-last-1;ply=local_mask.bit_count();l=local_mask.bit_length()-1
    public_last=last+1+l if ply else last
    if ply>depth or (ply==depth and public_last<k-1):return None
    seat=ply%2
    prior=0
    for j in range(ply):
        if j%2==seat:
            prior+=comb(n,j)+comb(n,j+1)
            if j==0 and last<0:prior-=1
    if ply==depth:
        # Only the terminal last-claim nodes have real rows at the frontier.
        before=rank(local_mask)-comb(n-1,ply)
        return seat,prior+before,[0]
    if ply:
        lower=sum(comb(j,ply-1)*(n-j) for j in range(ply-1,l))
        within=rank(local_mask)-comb(l,ply)
        prior+=lower+within*(n-l)
    columns=([0] if public_last>=0 else [])+list(range(public_last+2,k+1))
    return seat,prior,columns


def save_page(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp')
    arrays=[(name+str(i),z.detach().cpu().contiguous()) for name in ('p','bounds') for i,z in enumerate(data.get(name,[]))]
    header=dict(arrays=[dict(name=name,shape=list(z.shape),dtype=str(z.numpy().dtype),bytes=z.numel()*z.element_size())
                        for name,z in arrays],metadata={k:v for k,v in data.items() if k not in ('p','bounds')})
    raw_header=json.dumps(header,allow_nan=False).encode();block_bytes=16*2**20
    codec=zstd.ZstdCompressor(level=3,write_checksum=True)
    with temp.open('wb') as f:
        f.write(b'PBS6PAGE1');f.write(struct.pack('<Q',len(raw_header)));f.write(raw_header)
        for _,z in arrays:
            if not z.numel():continue
            view=memoryview(z.numpy().reshape(-1)).cast('B')
            for start in range(0,len(view),block_bytes):
                packed=codec.compress(view[start:start+block_bytes])
                f.write(struct.pack('<Q',len(packed)));f.write(packed)
        f.flush();os.fsync(f.fileno())
    temp.replace(path)
    return dict(file=path.name,bytes=path.stat().st_size,sha256=sha(path))


def load_page(path,expected_sha=None):
    path=Path(path)
    checksum=hashlib.sha256();block_bytes=16*2**20;codec=zstd.ZstdDecompressor()
    with path.open('rb') as f:
        def read(n):
            value=f.read(n)
            if len(value)!=n:raise ValueError('Truncated policy page')
            checksum.update(value);return value
        if read(9)!=b'PBS6PAGE1':raise ValueError('Unknown policy page format')
        length=struct.unpack('<Q',read(8))[0]
        if length>2**20:raise ValueError('Oversized page header')
        header=json.loads(read(length));out=header['metadata'];out.update(p=[],bounds=[])
        for item in header['arrays']:
            a=np.empty(item['shape'],dtype=item['dtype']);view=memoryview(a.reshape(-1)).cast('B') if a.size else b''
            if len(view)!=item['bytes']:raise ValueError('Page array layout mismatch')
            for start in range(0,len(view),block_bytes):
                length=struct.unpack('<Q',read(8))[0]
                if length>block_bytes*2:raise ValueError('Oversized page block')
                raw=codec.decompress(read(length),max_output_size=block_bytes)
                if len(raw)!=min(block_bytes,len(view)-start):raise ValueError('Bad decompressed block length')
                view[start:start+len(raw)]=raw
            key='bounds' if item['name'].startswith('bounds') else 'p';out[key].append(torch.from_numpy(a))
        if f.read(1):raise ValueError('Uncommitted policy page tail')
    if expected_sha is not None and checksum.hexdigest()!=expected_sha:raise ValueError(f'Corrupt policy page {path.name}')
    return out


class PagedOpening:
    def __init__(self,folder,max_cached_pages=2):
        self.folder=Path(folder);self.manifest=json.loads((self.folder/'policy.json').read_text())
        if not self.manifest.get('complete'):raise ValueError('Opening export is not complete')
        self.k=self.manifest['claims'];self.metrics=self.manifest['metrics'];self.history=0
        self.root_own=[torch.tensor(x,dtype=torch.float32) for x in self.manifest['root_own']]
        upper=self.manifest['upper'];self.upper=load_page(self.folder/upper['file'],upper['sha256'])
        self.cache=OrderedDict();self.max_cached_pages=max_cached_pages

    def page(self,history):
        cc=claims(history);prefix=(1<<cc[0])|(1<<cc[1]);key=str(prefix)
        if key not in self.cache:
            meta=self.manifest['pages'][key]
            self.cache[key]=load_page(self.folder/meta['file'],meta['sha256'])
        self.cache.move_to_end(key)
        while len(self.cache)>self.max_cached_pages:self.cache.popitem(last=False)
        return self.cache[key],prefix,cc[1]

    def child(self,history):
        cc=claims(history)
        if len(cc)<6:return None
        prefix=sum(1<<c for c in cc[:6]);meta=self.manifest.get('children',{}).get(str(prefix))
        if meta is None:return None
        key='child:'+meta['file']
        if key not in self.cache:self.cache[key]=load_page(self.folder/meta['file'],meta['sha256'])
        self.cache.move_to_end(key)
        while len(self.cache)>self.max_cached_pages:self.cache.popitem(last=False)
        return self.cache[key],prefix,cc[5],meta['row']

    def block(self,seat):return PagedBlock(self,seat)

    def early(self,history):
        cc=claims(history)
        if len(cc) not in (2,3):return None
        prefix=(1<<cc[0])|(1<<cc[1]);meta=self.manifest.get('early',{}).get(str(prefix))
        if meta is None:return None
        key='early:'+meta['file']
        if key not in self.cache:self.cache[key]=load_page(self.folder/meta['file'],meta['sha256'])
        self.cache.move_to_end(key)
        while len(self.cache)>self.max_cached_pages:self.cache.popitem(last=False)
        return self.cache[key],prefix,cc[1],meta['row']

    def has_extension(self,prefix):return str(prefix) in self.manifest.get('children',{})


from scripts.pbs_sog import PolicyBlock


class PagedBlock(PolicyBlock):
    def __init__(self,plan,seat):
        self.plan,self.seat=plan,seat
        self.history,self.k,self.metrics=0,plan.k,plan.metrics

    def covers(self,history):
        if history.bit_count()%2!=self.seat:return False
        if history.bit_count()<6 or history.bit_length()==self.k:return True
        cc=claims(history)
        prefix=sum(1<<c for c in cc[:6])
        return len(cc)<8 and self.plan.has_extension(prefix)

    def rows(self,history):
        assert self.covers(history)
        if history.bit_length()==self.k:
            out=torch.zeros(self.plan.root_own[0].shape[-1],self.k+1);out[:,0]=1
            return out
        child=self.plan.child(history);early=self.plan.early(history);row=0
        if child is not None:data,prefix,last,row=child;mask=history>>(last+1);depth=2
        elif history.bit_count()<2:data=self.plan.upper;last=-1;mask=history;depth=2
        elif early is not None:data,prefix,last,row=early;mask=history>>(last+1);depth=2
        else:
            data,prefix,last=self.plan.page(history);mask=history>>(last+1);depth=4
        seat,start,columns=row_location(self.k,last,mask,depth)
        assert seat==self.seat
        values=data['p'][seat]
        out=torch.zeros(values.shape[-1],self.k+1,dtype=torch.float32)
        out[:,columns]=values[row,start:start+len(columns)].T.float()
        return out

    def summary(self,history,device):
        child=self.plan.child(history);row=0
        if child is not None:
            page,prefix,last,row=child;expected_depth=1 if self.seat==0 else 2
        else:
            page,prefix,last=self.plan.page(history);expected_depth=3 if self.seat==0 else 4
        mask=history>>(last+1)
        if mask.bit_count()!=expected_depth:raise ValueError('History is not a uniform-six handoff anchor')
        bound=page['bounds'][self.seat][row:row+1,rank(mask)].to(device).float()
        reaches=[z.to(device).clone() for z in self.plan.root_own]
        before=0
        for c in claims(history):
            actor=before.bit_count()%2
            reaches[actor]*=self.plan.block(actor).rows(before)[:,c+1].to(device)[None]
            before|=1<<c
        own=reaches[self.seat];own=own/own.sum(-1,keepdim=True).clamp_min(1e-30)
        other=reaches[1-self.seat];total=other.sum(-1,keepdim=True);fallback=bool((total<=1e-30).any())
        other=torch.where(total>1e-30,other/total.clamp_min(1e-30),torch.full_like(other,1/other.shape[-1]))
        return RegularizedSummary(history,self.seat,own,bound,other,fallback)


@torch.no_grad()
def suffix_export(e,roots,*,overrides=None,return_br=False):
    """Average real actions and correct rich-game handoff bounds, in chunks."""
    # Stream arenas own their workspace. Closing it would allocate a second
    # full set of hand-expanded arrays on the next backup.
    if not hasattr(e,'arena'):e.close()
    e.updating=False;p=e.average()
    reach=(e.scratch_reaches if hasattr(e,'scratch_reaches') else e.reaches)(p,*roots)
    n=e.tree.k-e.tree.last-1;off=e.tree.masks.offsets
    anchors=[];depth=e.tree.base_depth
    for seat,ply in ((0,depth-1),(1,depth)):
        count=comb(n-2,ply) if seat==0 and n>=depth+1 else comb(n-1,ply) if seat==1 and n>=depth+1 else 0
        anchors.append(torch.arange(count,device=e.d.device)+off[ply] if count else
                       torch.empty(0,device=e.d.device,dtype=torch.int64))
    bounds=[];root_br=[None,None]
    for seat in (0,1):
        initial=e._workspace()[2] if hasattr(e,'arena') else e.d.new_empty(e.batch,e.tree.n,len(e.d))
        if len(e.tree.boundary):e.leaves(reach,1-seat,initial_values=initial,best_response=True)
        if overrides is not None:
            batch,nodes,values=overrides
            initial[batch,nodes]=values[1-seat]
        br,_=e.backup(p,reach,1-seat,None,best_response=True,initial_values=initial,return_q=False)
        root_br[1-seat]=br[:,0].clone()
        parts=[]
        for start in range(0,len(anchors[seat]),4096):
            ii=anchors[seat][start:start+4096]
            mass=reach[seat][:,ii]@(e.d if seat==0 else e.d.T)
            parts.append((br[:,ii]/mass.clamp_min(1e-30)).cpu())
        bounds.append(torch.cat(parts,1) if parts else torch.empty(e.batch,0,len(e.d)))
        del br,initial,parts
    return (p,bounds,root_br) if return_br else (p,bounds)


from scripts.pbs_regularized_gadget import RegularizedPolicy
from scripts.pbs_sog import SOGPolicy


class PagedPolicy(RegularizedPolicy):
    def __init__(self,search,seat,opening,**kwargs):
        # Keep the paged block's own summary implementation at the first
        # handoff; later solves use the existing G50 regularized policy.
        SOGPolicy.__init__(self,search,seat,opening.block(seat),**kwargs)
