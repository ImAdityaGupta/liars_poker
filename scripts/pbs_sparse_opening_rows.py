"""Stream selected rows from verified compressed construction-draw banks."""
import hashlib,json
from pathlib import Path
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range


def selected_rows(folder,name,edges,chunk_bytes=16<<20):
    import zstandard as zstd
    folder=Path(folder);spec=json.loads((folder/'arrays.json').read_text())[name]
    shape=spec['shape'];assert len(shape)==3
    draws,total,hands=shape;edges=np.asarray(sorted(set(map(int,edges))),dtype=np.int64)
    wanted=(np.arange(draws)[:,None]*total+edges[None]).ravel();dtype=np.dtype(spec['dtype'])
    result=np.empty((len(wanted),hands),dtype=dtype);row_bytes=hands*dtype.itemsize
    rows_per_chunk=max(1,chunk_bytes//row_bytes);buffer=bytearray(rows_per_chunk*row_bytes)
    digest=hashlib.sha256();offset=0;at=0
    with (folder/(name+'.zst')).open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as stream:
        while offset<draws*total:
            count=min(rows_per_chunk,draws*total-offset);view=memoryview(buffer)[:count*row_bytes];done=0
            while done<len(view):
                size=stream.readinto(view[done:]);assert size,'Truncated opening bank';done+=size
            digest.update(view);end=np.searchsorted(wanted,offset+count)
            if end>at:result[at:end]=np.frombuffer(view,dtype=dtype).reshape(count,hands)[wanted[at:end]-offset]
            at=end;offset+=count
        assert not stream.read(1)
    assert digest.hexdigest()==spec['sha256'],'Opening bank checksum mismatch'
    return torch.from_numpy(result.reshape(draws,len(edges),hands)),dict(zip(edges.tolist(),range(len(edges))))


def states_from_rows(topology,roots,sampled,belief,lookup,seat,device='cpu'):
    """Same public-history belief update as GeneralPopulation, no scoring state."""
    result={};particles,_,hands=sampled.shape
    for root in roots:
        _,path,boundary=topology.route(0,root);assert boundary==root
        for particle in range(particles):
            x=torch.full((1,hands),1/hands,device=device);y=x.clone();own=torch.ones(hands,dtype=torch.float64)
            for actor,edge in path:
                row=lookup[edge];b=belief[particle:particle+1,row].to(device)
                if actor==0:x=valid_range(x*b)
                else:y=valid_range(y*b)
                if actor==seat:own*=sampled[particle,row].double()
            result[root,particle]=dict(root=root,particle=particle,seat=seat,x=x.cpu(),y=y.cpu(),own=own)
    return result
