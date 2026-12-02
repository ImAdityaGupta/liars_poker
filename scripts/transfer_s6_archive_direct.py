"""Scoped, restartable parallel archive transfer. Run on source/helper Linux.

Source forced-command key can read ONLY the manifest's archive files. No key
from the laptop is copied. Every large chunk and final file is SHA-256 checked.
Destination is required to be the separately mounted /archive volume.
"""
import argparse,concurrent.futures,hashlib,json,os,shlex,subprocess,sys,tarfile,time,threading
from pathlib import Path
import zstandard

SOURCE=Path('/root/liars_poker/artifacts/s6_storage_20261202/payload')
WORK=Path('/root/archive_transfer')
DEST=Path('/archive/showdown_s6')
CHUNK=256*2**20
SMALL=16*2**20

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def spec(root):
    data=json.loads((root/'MANIFEST.json').read_text())
    assert data['bytes']==240914042237 and len(data['files'])==1702
    assert all(not Path(r['path']).is_absolute() and '..' not in Path(r['path']).parts for r in data['files'])
    return data

def serve():
    args=shlex.split(os.environ.get('SSH_ORIGINAL_COMMAND',''))
    data=spec(SOURCE);rows={r['path']:r for r in data['files']}
    if args==['read-archive-small']:
        with zstandard.ZstdCompressor(level=1).stream_writer(sys.stdout.buffer,closefd=False) as z,tarfile.open(fileobj=z,mode='w|') as tar:
            tar.add(SOURCE/'MANIFEST.json',arcname='MANIFEST.json',recursive=False)
            for r in data['files']:
                if r['bytes']<=SMALL:tar.add(SOURCE/r['path'],arcname=r['path'],recursive=False)
        return
    if len(args)!=4 or args[0]!='read-archive-range':raise ValueError('Read-only archive command rejected')
    name=args[1];offset,length=map(int,args[2:]);row=rows[name]
    assert row['bytes']>SMALL and offset>=0 and 0<length<=CHUNK and offset+length<=row['bytes']
    with (SOURCE/name).open('rb',buffering=0) as f:f.seek(offset);raw=f.read(length)
    assert len(raw)==length
    sys.stdout.buffer.write(hashlib.sha256(raw).digest())
    with zstandard.ZstdCompressor(level=1).stream_writer(sys.stdout.buffer,closefd=False) as z:z.write(raw)

def authorize():
    public=(SOURCE.parent/'archive_helper.pub').read_text().strip()
    assert public.startswith('ssh-ed25519 ') and '\n' not in public
    auth=Path('/root/.ssh/authorized_keys');original=auth.read_text()
    lines=[line for line in original.splitlines() if public.split()[1] not in line]
    lines.append('restrict,command="/venv/main/bin/python '+str(SOURCE.parent/'transfer_s6_archive_direct.py')+' serve" '+public)
    auth.write_text('\n'.join(lines)+'\n');print('Authorized read-only archive ranges only')

def pull(host,port,workers):
    assert os.path.ismount('/archive'),'Persistent archive volume is not mounted'
    DEST.mkdir(parents=True,exist_ok=True);WORK.mkdir(exist_ok=True)
    data=spec(WORK);rows={r['path']:r for r in data['files']}
    started=time.time();lock=threading.Lock();counter={'bytes':0,'chunks':0}
    def status(stage,**kw):
        value=dict(stage=stage,utc=time.time(),seconds=time.time()-started,total_bytes=data['bytes'],**counter,**kw)
        temp=WORK/'status.tmp';temp.write_text(json.dumps(value));temp.replace(WORK/'status.json')
    def cmd(remote):
        return ['ssh','-i',str(WORK/'read_key'),'-o','IdentitiesOnly=yes','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
          '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=3','-o','ConnectTimeout=30','-c','aes128-gcm@openssh.com',
          '-p',str(port),'root@'+host,remote]
    status('small_archive')
    if not (WORK/'small_verified.json').exists():
        with (WORK/'small_transfer.stderr').open('ab') as err:
            p=subprocess.Popen(cmd('read-archive-small'),stdout=subprocess.PIPE,stderr=err)
            with zstandard.ZstdDecompressor().stream_reader(p.stdout,closefd=False) as z,tarfile.open(fileobj=z,mode='r|') as tar:
                seen=set()
                for member in tar:
                    assert member.isfile() and member.name not in seen;seen.add(member.name)
                    if member.name=='MANIFEST.json':expected={'bytes':(WORK/'MANIFEST.json').stat().st_size,'sha256':digest(WORK/'MANIFEST.json')}
                    else:expected=rows[member.name];assert expected['bytes']<=SMALL
                    assert member.size==expected['bytes']
                    target=DEST/member.name;target.parent.mkdir(parents=True,exist_ok=True);tmp=target.with_name(target.name+'.incoming')
                    h=hashlib.sha256()
                    with tar.extractfile(member) as inp,tmp.open('wb') as out:
                        while block:=inp.read(2**20):h.update(block);out.write(block)
                    assert h.hexdigest()==expected['sha256'];tmp.replace(target)
            assert p.wait()==0
            assert seen=={'MANIFEST.json'}|{r['path'] for r in data['files'] if r['bytes']<=SMALL}
        (WORK/'small_verified.json').write_text(json.dumps({'files':len(seen),'utc':time.time()}))
    counter['bytes']=sum(r['bytes'] for r in data['files'] if r['bytes']<=SMALL)
    receipts=WORK/'ranges';receipts.mkdir(exist_ok=True);handles={};temps={};todo=[]
    for row in data['files']:
        if row['bytes']<=SMALL:continue
        name=row['path'];target=DEST/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and target.stat().st_size==row['bytes'] and digest(target)==row['sha256']:
            counter['bytes']+=row['bytes'];continue
        temp=target.with_name(target.name+'.incoming');fd=os.open(temp,os.O_RDWR|os.O_CREAT,0o600)
        os.ftruncate(fd,row['bytes']);handles[name]=fd;temps[name]=temp
        for offset in range(0,row['bytes'],CHUNK):todo.append((name,offset,min(CHUNK,row['bytes']-offset)))
    def transfer(task):
        name,offset,n=task;fd=handles[name]
        receipt=receipts/(hashlib.sha256(name.encode()).hexdigest()[:20]+'_'+str(offset)+'.json')
        if receipt.exists():
            saved=json.loads(receipt.read_text());h=hashlib.sha256();done=0
            while done<n:
                b=os.pread(fd,min(n-done,8*2**20),offset+done);assert b;h.update(b);done+=len(b)
            if h.hexdigest()==saved['sha256']:
                with lock:counter['bytes']+=n;counter['chunks']+=1;status('parallel_transfer')
                return
        for attempt in range(6):
            p=None
            try:
                with (WORK/('chunk_'+hashlib.sha256((name+str(offset)).encode()).hexdigest()[:16]+'.stderr')).open('ab') as err:
                    p=subprocess.Popen(cmd('read-archive-range '+shlex.quote(name)+' '+str(offset)+' '+str(n)),stdout=subprocess.PIPE,stderr=err)
                    expected=p.stdout.read(32);assert len(expected)==32,'Missing source chunk hash'
                    with zstandard.ZstdDecompressor().stream_reader(p.stdout,closefd=False) as z:
                        h=hashlib.sha256();done=0
                        while done<n:
                            block=z.read(min(n-done,8*2**20));assert block,'Truncated range';h.update(block)
                            view=memoryview(block);pos=offset+done
                            while view:
                                wrote=os.pwrite(fd,view,pos);assert wrote>0;view=view[wrote:];pos+=wrote
                            done+=len(block)
                        assert not z.read(1),'Oversized range'
                    assert p.wait(timeout=60)==0 and h.digest()==expected,'Chunk check failed'
                os.fsync(fd)
                receipt.write_text(json.dumps({'file':name,'offset':offset,'bytes':n,'sha256':h.hexdigest()}))
                with lock:counter['bytes']+=n;counter['chunks']+=1;status('parallel_transfer')
                return
            except Exception:
                if p is not None and p.poll() is None:p.kill();p.wait()
                if attempt==5:raise
                time.sleep(3+5*attempt)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:list(pool.map(transfer,todo))
    finally:
        for fd in handles.values():os.close(fd)
    status('full_file_hash_verification')
    for row in data['files']:
        path=temps.get(row['path'],DEST/row['path']);assert path.stat().st_size==row['bytes'] and digest(path)==row['sha256'],row['path']
        if row['path'] in temps:path.replace(DEST/row['path'])
    result={'passed':True,'stage':'destination_all_files_hash_verified','files':len(data['files']),'bytes':data['bytes'],
        'manifest_sha256':digest(DEST/'MANIFEST.json'),'destination':str(DEST),'utc':time.time(),'seconds':time.time()-started,'workers':workers}
    (WORK/'verified.json').write_text(json.dumps(result,indent=2));status('verified');print(json.dumps(result),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['serve','authorize','key','pull','launch']);a.add_argument('--host');a.add_argument('--port',type=int);a.add_argument('--workers',type=int,default=8);args=a.parse_args()
    if args.action=='serve':serve()
    elif args.action=='authorize':authorize()
    elif args.action=='key':
        WORK.mkdir(exist_ok=True)
        if not (WORK/'read_key').exists():subprocess.run(['ssh-keygen','-t','ed25519','-N','','-f',str(WORK/'read_key')],check=True,stdout=subprocess.DEVNULL)
        print((WORK/'read_key.pub').read_text().strip())
    elif args.action=='pull':
        try:pull(args.host,args.port,args.workers)
        except Exception:
            import traceback
            (WORK/'failed.json').write_text(json.dumps({'utc':time.time(),'error':traceback.format_exc()}));raise
    else:
        with (WORK/'transfer.log').open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,__file__,'pull','--host',args.host,'--port',str(args.port),'--workers',str(args.workers)],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print(json.dumps({'pid':p.pid}))
