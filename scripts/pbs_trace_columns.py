"""Transpose the small upper-policy trace into bounded per-partition streams.

The source trace is authoritative. These checksum-protected derivative files
can be rebuilt, and avoid retaining tens of GiB of dense trace during recovery.
"""
from pathlib import Path
import hashlib
import json
import os
import shutil
import struct
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import atomic


class TraceColumns:
    def __init__(self,writer,indices,*,chunk=64,progress=None,max_disk_gib=2):
        self.writer,self.indices,self.chunk,self.progress=writer,indices,chunk,progress
        self.max_bytes=int(max_disk_gib*2**30);self.direct=False
        self.folder=writer.folder/'columns';self.folder.mkdir(exist_ok=True)
        self.path=self.folder/'columns.json'
        self.manifest=json.loads(self.path.read_text()) if self.path.exists() else dict(count=0,source=[],parts=[[] for _ in indices])
        old=self.manifest['count'];hashes=[r['sha256'] for r in writer.manifest['records']]
        if old>writer.count or hashes[:old]!=self.manifest['source']:raise ValueError('Derived trace does not match authoritative source')
        if len(self.manifest['parts'])!=len(indices):raise ValueError('Trace partition layout changed')

    def build(self):
        def bounded():
            count=self.manifest['count']
            used=sum(r['bytes'] for rows in self.manifest['parts'] for r in rows)
            estimate=used*self.writer.count/max(1,count)
            return self.max_bytes<=0 or estimate>self.max_bytes or shutil.disk_usage(self.folder).free<3*2**30
        if bounded():
            self.direct=True
            if self.progress:self.progress(stage='trace_direct_replay',updates=self.writer.count,reason='bounded_derived_storage')
            return self
        codec=zstd.ZstdCompressor(level=1,write_checksum=True)
        while self.manifest['count']<self.writer.count:
            begin=self.manifest['count'];end=min(begin+self.chunk,self.writer.count)
            rows=[self.writer.record(i)[0] for i in range(begin,end)]
            upper=[np.stack([r[j] for r in rows]) for j in range(3)]
            pending=[]
            for pi,(first,response) in enumerate(self.indices):
                values=np.stack((upper[0][:,first],upper[2][:,first],upper[1][:,response]),1)
                packed=codec.compress(values.tobytes());info=self.manifest['parts'][pi]
                offset=sum(r['bytes'] for r in info)
                path=self.folder/f'{pi}.trace'
                with path.open('r+b' if path.exists() else 'w+b') as f:
                    f.seek(offset);f.write(packed);f.truncate();f.flush();os.fsync(f.fileno())
                pending.append(dict(offset=offset,bytes=len(packed),shape=list(values.shape),sha256=hashlib.sha256(packed).hexdigest()))
            for dst,row in zip(self.manifest['parts'],pending):dst.append(row)
            self.manifest.update(count=end,source=[r['sha256'] for r in self.writer.manifest['records'][:end]])
            atomic(self.path,self.manifest)
            if self.progress:self.progress(stage='trace_transpose',update=end,updates=self.writer.count)
            if bounded():
                self.direct=True
                if self.progress:self.progress(stage='trace_direct_replay',updates=self.writer.count,reason='bounded_derived_storage')
                break
        return self

    def read(self,index):
        if self.direct:
            first,response=self.indices[index]
            h=self.writer.record(0)[0][0].shape[-1]
            out=[torch.empty(self.writer.count,len(first),h,dtype=torch.float32) for _ in range(3)]
            for i in range(self.writer.count):
                row,_=self.writer.record(i)
                for dst,value in zip(out,(row[0][first],row[2][first],row[1][response])):
                    dst[i].copy_(torch.from_numpy(value.copy()))
            return out
        if self.manifest['count']!=self.writer.count:raise ValueError('Trace columns are incomplete')
        info=self.manifest['parts'][index];shape=list(info[0]['shape']);shape[0]=self.writer.count
        out=np.empty(shape,np.float32);at=0
        with (self.folder/f'{index}.trace').open('rb') as f:
            for item in info:
                f.seek(item['offset']);packed=f.read(item['bytes'])
                if hashlib.sha256(packed).hexdigest()!=item['sha256']:raise ValueError('Corrupt derived trace block')
                raw=zstd.ZstdDecompressor().decompress(packed)
                data=np.frombuffer(raw,np.float32).reshape(item['shape']);out[at:at+len(data)]=data;at+=len(data)
        assert at==len(out)
        return [torch.from_numpy(out[:,j].copy()) for j in range(3)]
