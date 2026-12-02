"""Scoped read-only, compressed parallel export transfer; private key stays on VM."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import zstandard

BASE=Path('/root/liars_poker/artifacts/pbs_six_duel_20261201')
FRAME=BASE/'source2580/frames.bin'
KEY=Path('/root/liars_poker/artifacts/pbs_uniform_six_20261129/migration_1tb_20261201/transfer_key')
SIZE=45164240872
SHA='8e5bbbaa033cc4d7061adefb2559a57f4e4220422355bc0899b509a460f417ac'


def serve():
    args=shlex.split(os.environ.get('SSH_ORIGINAL_COMMAND',''))
    if len(args)!=4 or args[0]!='read-duel-range':raise ValueError('Read-only command rejected')
    name=args[1]
    if name not in ('frames.bin','solver.pt','environment.pt','manifest.json'):raise ValueError('File rejected')
    source=FRAME.parent/name;offset,length=map(int,args[2:])
    if offset<0 or length<1 or length>512*2**20 or offset+length>source.stat().st_size:raise ValueError('Invalid range')
    with source.open('rb',buffering=0) as f:
        f.seek(offset);raw=f.read(length)
    if len(raw)!=length:raise EOFError('Incomplete source')
    sys.stdout.buffer.write(hashlib.sha256(raw).digest())
    with zstandard.ZstdCompressor(level=1).stream_writer(sys.stdout.buffer,closefd=False) as writer:
        writer.write(raw)


def pull(host,port,workers):
    work=BASE/'ranges';work.mkdir(parents=True,exist_ok=True)
    specs=json.loads((BASE/'source2580/export_verified.json').read_text())['files']
    handles={};temps={}
    for spec in specs:
        name=spec['path'];temps[name]=FRAME.parent/(name+'.parallel.tmp')
        handles[name]=os.open(temps[name],os.O_RDWR|os.O_CREAT,0o600)
        os.ftruncate(handles[name],spec['bytes'])
    chunk=512*2**20;started=time.time()
    def transfer(task):
        name,offset,n=task;fd=handles[name];receipt=work/f'{name}_{offset}.json'
        if receipt.exists():return
        for attempt in range(4):
            p=None
            try:
                cmd=['ssh','-i',str(KEY),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
                    '-o','StrictHostKeyChecking=accept-new','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3',
                    '-c','aes128-gcm@openssh.com','-p',str(port),'root@'+host,f'read-duel-range {name} {offset} {n}']
                p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                expected=p.stdout.read(32)
                if len(expected)!=32:raise EOFError(p.stderr.read().decode())
                reader=zstandard.ZstdDecompressor().stream_reader(p.stdout,closefd=False)
                h=hashlib.sha256();done=0
                while done<n:
                    block=reader.read(min(n-done,8*2**20))
                    if not block:raise EOFError('Truncated compressed range')
                    h.update(block);view=memoryview(block);at=offset+done
                    while view:
                        wrote=os.pwrite(fd,view,at);view=view[wrote:];at+=wrote
                    done+=len(block)
                assert not reader.read(1),'Oversized range'
                if p.wait()!=0 or h.digest()!=expected:raise ValueError('Range verification failed')
                os.fsync(fd)
                receipt.write_text(json.dumps(dict(file=name,offset=offset,bytes=n,sha256=h.hexdigest())))
                print(json.dumps(dict(file=name,offset=offset,bytes=n,seconds=time.time()-started)),flush=True);return
            except Exception:
                if p is not None and p.poll() is None:p.kill();p.wait()
                if attempt==3:raise
                time.sleep(2+attempt*3)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            tasks=[(s['path'],offset,min(chunk,s['bytes']-offset)) for s in specs for offset in range(0,s['bytes'],chunk)]
            list(pool.map(transfer,tasks))
    finally:
        for fd in handles.values():os.close(fd)
    for spec in specs:
        temp=temps[spec['path']]
        with temp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==spec['sha256']
    for spec in specs:temps[spec['path']].replace(FRAME.parent/spec['path'])
    (BASE/'parallel_verified.json').write_text(json.dumps(dict(bytes=SIZE,sha256=SHA,seconds=time.time()-started,workers=workers)))


def authorize():
    public=(BASE/'destination.pub').read_text().strip()
    assert public.startswith('ssh-ed25519 ') and '\n' not in public
    auth=Path('/root/.ssh/authorized_keys')
    lines=[line for line in auth.read_text().splitlines() if public.split()[1] not in line]
    lines.append(f'restrict,command="/venv/main/bin/python {BASE}/transfer_six_duel_ranges.py serve" '+public)
    auth.write_text('\n'.join(lines)+'\n')
    print('Existing transfer key restricted to read-only exported average ranges')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','authorize','pull','launch'])
    p.add_argument('--host',default='84.216.160.221');p.add_argument('--port',type=int,default=40084)
    p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    if a.action=='serve':serve()
    elif a.action=='authorize':authorize()
    elif a.action=='pull':pull(a.host,a.port,a.workers)
    else:
        with (BASE/'parallel_transfer.log').open('ab',buffering=0) as f:
            child=subprocess.Popen([sys.executable,__file__,'pull','--host',a.host,'--port',str(a.port),'--workers',str(a.workers)],
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)))
