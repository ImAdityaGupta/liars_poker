"""Small durable checkpoint: upper policies plus the current upper solver.

Suffix regrets are reproducibly reconstructed from this trace. Records are
individually compressed and hashed; only the committed manifest is authoritative
after interruption. No large experiment state is buffered into a BytesIO.
"""
from pathlib import Path
import hashlib
import copy
import io
import json
import os
import shutil
import struct
import time
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import atomic,sha


class UpperTrace:
    def __init__(self,folder,identity,*,create=False):
        self.folder=Path(folder);self.identity=json.loads(json.dumps(identity))
        self.path=self.folder/'upper.trace';self.manifest_path=self.folder/'trace.json'
        if self.manifest_path.exists():
            self.manifest=json.loads(self.manifest_path.read_text())
            if self.manifest['identity']!=self.identity:raise ValueError('Trace identity mismatch')
            for item in self.manifest.get('growth',[]):
                if 'expansions' not in item:
                    path=self.folder/item['file']
                    if sha(path)!=item['sha256']:raise ValueError('Corrupt growth record')
                    with path.open('rb') as f:
                        with zstd.ZstdDecompressor().stream_reader(f) as reader:
                            item['expansions']=json.load(io.TextIOWrapper(reader,encoding='utf8'))
                    if len(item['expansions'])!=item['selected']:raise ValueError('Growth record count mismatch')
        elif create:
            self.folder.mkdir(parents=True,exist_ok=True)
            if self.path.exists() and self.path.stat().st_size:raise ValueError('Uncommitted existing trace; inspect before reuse')
            self.manifest=dict(identity=self.identity,records=[],committed_bytes=0,checkpoint=None)
            atomic(self.manifest_path,self.manifest)
        else:raise FileNotFoundError(self.manifest_path)
        self.compressor=zstd.ZstdCompressor(level=1,write_checksum=True)

    @property
    def count(self):return len(self.manifest['records'])

    def disk_manifest(self):
        out=dict(self.manifest)
        out['growth']=[{k:v for k,v in g.items() if k!='expansions'} if 'file' in g else g
                       for g in self.manifest.get('growth',[])]
        return out

    def flush(self):
        temporary=self.manifest_path.with_suffix('.json.tmp')
        with temporary.open('w',encoding='utf8') as f:
            json.dump(self.disk_manifest(),f,allow_nan=False);f.flush();os.fsync(f.fileno())
        temporary.replace(self.manifest_path)
        if os.name!='nt':
            fd=os.open(self.folder,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)

    def commit_growth(self,iteration,expansions):
        if iteration!=self.count:raise ValueError('Growth must follow a committed complete iteration')
        growth=self.manifest.setdefault('growth',[])
        if growth and growth[-1]['iteration']>=iteration:raise ValueError('Duplicate/out-of-order growth commit')
        path=self.folder/f'growth_{len(growth)+1:04d}.json.zst';temp=path.with_suffix('.tmp')
        with temp.open('wb') as f:
            with zstd.ZstdCompressor(level=3,write_checksum=True).stream_writer(f,closefd=False) as stream:
                with io.TextIOWrapper(stream,encoding='utf8',write_through=False) as text:
                    json.dump(expansions,text,separators=(',',':'))
            f.flush();os.fsync(f.fileno())
        temp.replace(path)
        growth.append(dict(iteration=iteration,expansions=expansions,file=path.name,sha256=sha(path),selected=len(expansions)))
        self.flush()

    def counters(self):
        return np.asarray([i-r['metadata'].get('stage_start',0) for i,r in enumerate(self.manifest['records'])],np.float32)

    def rollback_to(self,saved,top):
        """Publish a restored full image's journal prefix, without replaying a tail.

        Rotating upper_0/1 files may have been overwritten since the image.
        Write a new immutable upper checkpoint before switching trace.json.
        Leave physical trace bytes untouched until append replaces the tail.
        An interruption before the manifest switch therefore leaves the old
        journal usable; one after it leaves the new prefix usable.
        """
        n=len(saved['records'])
        if saved['identity']!=self.identity or saved['records']!=self.disk_manifest()['records'][:n] or n>self.count:
            raise ValueError('Rollback image does not match journal prefix')
        from scripts.pbs_direct_checkpoint import durable_json
        token=time.time_ns()
        durable_json(self.folder/f'rollback_{token}.json',dict(
            from_iteration=self.count,to_iteration=n,previous_manifest=self.disk_manifest()))
        checkpoint=self.folder/f'upper_restart_{n}_{token}.pt.zst'
        temp=checkpoint.with_suffix('.tmp')
        state=dict(iteration=n,reg=[z.cpu() for z in top.reg],sums=[z.cpu() for z in top.sums],
                   p=[z.cpu() for z in top.p],counter=top.counter.cpu(),value_sum=[z.cpu() for z in top.value_sum])
        with temp.open('wb') as f:
            with zstd.ZstdCompressor(level=1,write_checksum=True).stream_writer(f,closefd=False) as stream:
                torch.save(state,stream)
            f.flush();os.fsync(f.fileno())
        temp.replace(checkpoint)
        # Published policies hard-link this journal. Subsequent append would
        # overwrite their saved tail after rollback. Detach a complete copy
        # first: if killed before trace.json switches, the old manifest still
        # sees its complete old journal, and every publication stays immutable.
        if self.path.stat().st_nlink>1:
            detached=self.folder/f'upper_rollback_{token}.tmp'
            shutil.copyfile(self.path,detached)
            with detached.open('rb') as f:os.fsync(f.fileno())
            os.replace(detached,self.path)
        restored=copy.deepcopy(saved)
        if 'target_final_updates' in self.manifest:
            restored['target_final_updates']=self.manifest['target_final_updates']
        restored.update(checkpoint=checkpoint.name,checkpoint_sha256=sha(checkpoint))
        durable_json(self.manifest_path,restored)
        self.manifest=UpperTrace(self.folder,self.identity).manifest

    def child_kernels(self):
        return [r.get('metadata',{}).get('child_kernel','legacy') for r in self.manifest['records']]

    def append(self,policies,top,*,metadata=None):
        """Commit one complete global update; callers provide all three arrays."""
        arrays=[np.ascontiguousarray(p,dtype=np.float32) for p in policies]
        header=dict(shapes=[list(p.shape) for p in arrays],metadata=metadata or {})
        header_bytes=json.dumps(header,allow_nan=False).encode()
        payload=struct.pack('<Q',len(header_bytes))+header_bytes+b''.join(p.tobytes() for p in arrays)
        encoded=self.compressor.compress(payload)
        offset=self.manifest['committed_bytes']
        with self.path.open('r+b' if self.path.exists() else 'w+b') as f:
            f.seek(offset);f.write(encoded);f.truncate();f.flush();os.fsync(f.fileno())
        number=self.count+1
        checkpoint=self.folder/f'upper_{number%2}.pt.zst';temp=checkpoint.with_suffix('.tmp')
        state=dict(iteration=number,reg=[z.cpu() for z in top.reg],sums=[z.cpu() for z in top.sums],
                   p=[z.cpu() for z in top.p],counter=top.counter.cpu(),value_sum=[z.cpu() for z in top.value_sum])
        with temp.open('wb') as f:
            with zstd.ZstdCompressor(level=1,write_checksum=True).stream_writer(f,closefd=False) as stream:
                torch.save(state,stream)
            f.flush();os.fsync(f.fileno())
        temp.replace(checkpoint)
        record=dict(offset=offset,bytes=len(encoded),sha256=hashlib.sha256(encoded).hexdigest(),metadata=metadata or {})
        self.manifest['records'].append(record);self.manifest['committed_bytes']=offset+len(encoded)
        self.manifest['checkpoint']=checkpoint.name
        self.manifest['checkpoint_sha256']=sha(checkpoint)
        self.flush()

    def record(self,index):
        info=self.manifest['records'][index]
        with self.path.open('rb') as f:f.seek(info['offset']);data=f.read(info['bytes'])
        if hashlib.sha256(data).hexdigest()!=info['sha256']:raise ValueError(f'Corrupt upper trace record {index}')
        raw=zstd.ZstdDecompressor().decompress(data)
        n=struct.unpack('<Q',raw[:8])[0];header=json.loads(raw[8:8+n]);offset=8+n;arrays=[]
        for shape in header['shapes']:
            count=int(np.prod(shape));a=np.frombuffer(raw,np.float32,count=count,offset=offset).reshape(shape)
            arrays.append(a);offset+=count*4
        if offset!=len(raw):raise ValueError('Trace record layout mismatch')
        return arrays,header['metadata']

    def restore_top(self,top):
        path=self.folder/self.manifest['checkpoint']
        if 'checkpoint_sha256' in self.manifest and sha(path)!=self.manifest['checkpoint_sha256']:
            raise ValueError('Corrupt upper checkpoint')
        # The upper tree is only a few MiB, unlike the full suffix state.
        with path.open('rb') as f:
            raw=zstd.ZstdDecompressor().stream_reader(f).read()
        state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=False)
        if state['iteration']!=self.count:raise ValueError('Checkpoint/trace commit mismatch')
        for name in ('reg','sums','p','value_sum'):
            for a,b in zip(getattr(top,name),state[name]):a.copy_(b)
        top.counter.copy_(state['counter'])

    def dense(self,max_gib=40):
        if not self.count:raise ValueError('Empty upper trace')
        first,_=self.record(0)
        raw_bytes=self.count*sum(a.nbytes for a in first)
        if raw_bytes>max_gib*2**30:raise MemoryError('Upper trace exceeds configured replay RAM budget')
        arrays=[np.empty((self.count,*a.shape),np.float32) for a in first]
        for i in range(self.count):
            row,_=self.record(i)
            for dst,src in zip(arrays,row):dst[i]=src
        return arrays


def prefix_indices(top,plans):
    lookup={m:i for i,m in enumerate(top.tree.masks)};out=[]
    for plan in plans:
        first=[(history&-history).bit_length()-1 for history in plan['histories']]
        p2=[]
        for c in first:
            node=lookup[1<<c]
            edge=int(top.tree.offsets[node])+plan['second']-c
            p2.append(int(top.tree.local[edge]))
        out.append((first,p2))
    return out
