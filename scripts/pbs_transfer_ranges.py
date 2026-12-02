"""Resumable parallel read-only checkpoint transfer between our two rentals."""
import argparse, concurrent.futures, hashlib, json, os, shlex, subprocess, sys, time
from pathlib import Path

BASE=Path('/root/liars_poker')
REL='artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130'
FRAME=REL+'/restart/update_00002580_1796081460544674539/frames.bin'
SIZE=176629071147
WORK=BASE/'artifacts/pbs_uniform_six_20261129/migration_1tb_20261201'

def serve():
    command=os.environ.get('SSH_ORIGINAL_COMMAND','')
    if command.startswith('rsync '):
        os.execv('/usr/bin/rrsync',['rrsync','-ro',str(BASE)])
    args=shlex.split(command)
    if len(args)!=3 or args[0]!='read-checkpoint-range':raise ValueError('Read-only command rejected')
    offset,length=map(int,args[1:])
    if offset<0 or length<1 or offset+length>SIZE:raise ValueError('Invalid range')
    h=hashlib.sha256()
    with (BASE/FRAME).open('rb',buffering=0) as f:
        f.seek(offset)
        while length:
            block=f.read(min(length,8*2**20))
            if not block:raise EOFError()
            sys.stdout.buffer.write(block);h.update(block);length-=len(block)
    sys.stdout.buffer.write(h.digest());sys.stdout.buffer.flush()

def pull(workers):
    WORK.mkdir(exist_ok=True,parents=True)
    target=BASE/FRAME;target.parent.mkdir(exist_ok=True,parents=True)
    fd=os.open(target,os.O_RDWR|os.O_CREAT,0o600);os.ftruncate(fd,SIZE)
    chunk=2*2**30;start=time.time()
    def transfer(offset):
        length=min(chunk,SIZE-offset);receipt=WORK/f'range_{offset}.json'
        if receipt.exists():return
        for attempt in range(4):
            try:
                cmd=['ssh','-i',str(WORK/'transfer_key'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
                     '-o','StrictHostKeyChecking=accept-new','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=4',
                     '-c','aes128-gcm@openssh.com','-p','40084','root@84.216.160.221',
                     f'read-checkpoint-range {offset} {length}']
                p=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                h=hashlib.sha256();done=0
                while done<length:
                    block=p.stdout.read(min(8*2**20,length-done))
                    if not block:raise EOFError(p.stderr.read().decode())
                    h.update(block);view=memoryview(block);position=offset+done
                    while view:
                        n=os.pwrite(fd,view,position);view=view[n:];position+=n
                    done+=len(block)
                expected=p.stdout.read(32);rc=p.wait()
                if rc or expected!=h.digest():raise ValueError(f'Range hash mismatch/exit {rc}')
                os.fsync(fd)
                receipt.write_text(json.dumps(dict(offset=offset,length=length,sha256=h.hexdigest())))
                print(json.dumps(dict(offset=offset,bytes=length,elapsed=time.time()-start)),flush=True)
                return
            except Exception:
                if 'p' in locals() and p.poll() is None:p.kill();p.wait()
                if attempt==3:raise
                time.sleep(2+attempt*3)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(transfer,range(0,SIZE,chunk)))
    finally:os.close(fd)
    (WORK/'ranges_complete.json').write_text(json.dumps(dict(bytes=SIZE,seconds=time.time()-start,workers=workers)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['serve','pull','authorize','revoke']);p.add_argument('--workers',type=int,default=32);a=p.parse_args()
    if a.action=='serve':serve()
    elif a.action=='pull':pull(a.workers)
    elif a.action=='revoke':
        auth=Path('/root/.ssh/authorized_keys')
        lines=[line for line in auth.read_text().splitlines() if 'pbs-migration-63415361' not in line]
        auth.write_text('\n'.join(lines)+'\n');print('Temporary migration key revoked')
    else:
        auth=Path('/root/.ssh/authorized_keys');lines=auth.read_text().splitlines();out=[]
        for line in lines:
            if 'pbs-migration-63415361' in line:
                public=line[line.index('ssh-ed25519 '):]
                line='restrict,command="/venv/main/bin/python /tmp/pbs_transfer_ranges.py serve" '+public
            out.append(line)
        auth.write_text('\n'.join(out)+'\n');print('Scoped read-only range transfer enabled')
