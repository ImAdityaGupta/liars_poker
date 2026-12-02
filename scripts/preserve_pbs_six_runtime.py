"""Freeze source and create a portable policy bundle without cache duplication.

Source-only runtime archives exclude credentials, data, virtualenvs and git.
Policy bundles copy only the frozen committed trace prefix; a hard-linked live
trace may be longer. Every authoritative member is recorded and verified.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import time
import importlib.metadata
import platform
import zstandard as zstd
from scripts.pbs_six_common import ROOT,OUT,atomic,sha


def runtime(name):
    destination=OUT/'runtimes'/name
    if destination.exists():raise ValueError('Refuse to overwrite a frozen runtime')
    archive=OUT/'runtimes'/f'{name}.tar.gz';archive.parent.mkdir(parents=True,exist_ok=True)
    files=sorted(p for directory in ('scripts','liars_poker') for p in (ROOT/directory).rglob('*.py'))
    for directory in ('src',):
        if (ROOT/directory).exists():files+=sorted((ROOT/directory).rglob('*.py'))
    files += [p for p in (ROOT/'pyproject.toml',ROOT/'requirements.txt') if p.exists()]
    receipt={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in files}
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for p in files:tar.add(p,arcname=p.relative_to(ROOT),recursive=False)
    destination.mkdir()
    with tarfile.open(archive) as tar:tar.extractall(destination,filter='data')
    for name,digest in receipt.items():assert sha(destination/name)==digest,name
    os.symlink(ROOT/'artifacts',destination/'artifacts',target_is_directory=True)
    versions={}
    for package in ('torch','triton','numpy','zstandard','nvidia-nvcomp-cu12','nvidia-nvcomp-cu13'):
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:pass
    record=dict(source_sha256=sha(archive),files=receipt,bytes=archive.stat().st_size,
                python=platform.python_version(),packages=versions,
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(destination/'source_manifest.json',record)
    print(json.dumps(dict(runtime=str(destination),archive=str(archive),bytes=record['bytes'],sha256=record['source_sha256'])))


class LimitedReader:
    def __init__(self,stream,remaining):self.stream,self.remaining=stream,remaining
    def read(self,size=-1):
        n=self.remaining if size<0 else min(size,self.remaining)
        data=self.stream.read(n);self.remaining-=len(data);return data


def policy(path,output):
    folder=Path(path);manifest=json.loads((folder/'policy.json').read_text())
    trace=json.loads((folder/'trace.json').read_text())
    files=['policy.json','trace.json',manifest['upper']['file'],manifest['environment']['file'],trace['checkpoint']]
    files += [g['file'] for g in trace.get('growth',[]) if 'file' in g]
    files += [v['file'] for v in manifest.get('early',{}).values()]
    files=list(dict.fromkeys(files));sizes={f:(folder/f).stat().st_size for f in files}
    sizes['upper.trace']=trace['committed_bytes']
    output=Path(output)
    if output.exists():raise ValueError('Refuse to overwrite a policy archive')
    if shutil.disk_usage(output.parent).free<sum(sizes.values())+2**30:raise RuntimeError('Insufficient safe archive workspace')
    expected={f:sha(folder/f) for f in files}
    h=hashlib.sha256()
    with (folder/'upper.trace').open('rb') as f:
        left=sizes['upper.trace']
        while left:
            data=f.read(min(left,8*2**20))
            if not data:raise ValueError('Truncated frozen trace')
            h.update(data);left-=len(data)
    expected['upper.trace']=h.hexdigest()
    temporary=output.with_suffix('.tmp')
    with temporary.open('wb') as f:
        with zstd.ZstdCompressor(level=3,write_checksum=True).stream_writer(f,closefd=False) as packed:
            with tarfile.open(fileobj=packed,mode='w|') as tar:
                for name,size in sizes.items():
                    info=tarfile.TarInfo(name);info.size=size
                    with (folder/name).open('rb') as source:tar.addfile(info,LimitedReader(source,size))
        f.flush();os.fsync(f.fileno())
    seen={}
    with temporary.open('rb') as f:
        with zstd.ZstdDecompressor().stream_reader(f) as stream:
            with tarfile.open(fileobj=stream,mode='r|') as tar:
                for member in tar:
                    h=hashlib.sha256();source=tar.extractfile(member)
                    while block:=source.read(8*2**20):h.update(block)
                    seen[member.name]=h.hexdigest()
    assert seen==expected,'Archive verification failed'
    temporary.replace(output)
    receipt=dict(files=expected,raw_bytes=sum(sizes.values()),archive_bytes=output.stat().st_size,sha256=sha(output))
    atomic(output.with_suffix(output.suffix+'.json'),receipt);print(json.dumps(receipt))


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    r=sub.add_parser('runtime');r.add_argument('name')
    q=sub.add_parser('policy');q.add_argument('folder');q.add_argument('output')
    a=p.parse_args()
    if a.command=='runtime':runtime(a.name)
    else:policy(a.folder,a.output)
