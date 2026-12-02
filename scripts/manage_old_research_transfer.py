"""Deploy the selected stopped-disk pull and verify the streamed laptop archive."""
import argparse,hashlib,json,os,shutil,subprocess,sys,tarfile,time
from pathlib import Path
import zstandard
import paramiko
from scripts.manage_six_g0 import ROOT,rental,connect,command
from vastai.api.client import VastClient
from vastai.api import keys,storage
BASE=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'
DEST=ROOT/'artifacts/old_research_backup_20261202'
REMOTE='/root/liars_poker/artifacts/old_research_selected_20261202'
def save(name,x):
    BASE.mkdir(parents=True,exist_ok=True);(BASE/name).write_text(json.dumps(x,indent=2))
def client():return VastClient(api_key=(Path.home()/'.config/vastai/vast_api_key').read_text().strip(),timeout=60,retry=1)
def deploy():
    with connect(rental(63415361)) as c:
        save('old_pull_processes.json',dict(processes=command(c,'ps -eo pid,args')))
        command(c,'mkdir -p '+REMOTE)
        with c.open_sftp() as s:
            s.put('scripts/pull_old_research_selected.py',REMOTE+'/worker.py')
            for local,name in [('copy_manifest_20261202.json','selection.json'),('copy_files_20261202.txt','files.txt')]:
                path=ROOT/'artifacts/six_retirement_plan_20261201/61054688'/local
                try:exists=s.stat(REMOTE+'/'+name).st_size==path.stat().st_size
                except FileNotFoundError:exists=False
                if not exists:s.put(str(path),REMOTE+'/'+name)
        public=command(c,'/venv/main/bin/python '+REMOTE+'/worker.py key').strip()
        api=client()
        # Only the newly created public key is registered; never print any key material.
        listing=keys.show_ssh_keys(api)
        save('key_response_shape.json',dict(type=type(listing).__name__,fields=list(listing) if isinstance(listing,dict) else None,row_fields=[list(r) for r in listing] if isinstance(listing,list) else None))
        rows=listing if isinstance(listing,list) else listing.get('ssh_keys',listing.get('keys',[]))
        ids=[r['id'] for r in rows if r.get('public_key','').strip()==public]
        if not ids:
            created=keys.create_ssh_key(api,public)
            save('key_creation_shape.json',dict(type=type(created).__name__,fields=list(created) if isinstance(created,dict) else None))
            listing=keys.show_ssh_keys(api)
            rows=listing if isinstance(listing,list) else listing.get('ssh_keys',listing.get('keys',[]))
            ids=[r['id'] for r in rows if r.get('public_key','').strip()==public]
        assert len(ids)==1,'Could not identify temporary key for cleanup'
        save('temporary_transfer_key.json',dict(id=ids[0],created_utc=time.time(),must_remove=True))
        attached=keys.attach_ssh(api,61054688,public)
        save('temporary_key_attachment.json',dict(instance=61054688,key_id=ids[0],response_fields=list(attached)))
        transport=storage.copy(api,61054688,None,'/root/liars_poker/','local-selection')
        while isinstance(transport,str):transport=json.loads(transport)
        assert transport.get('success') and transport.get('src_port') and transport.get('src_addr')
        with c.open_sftp() as s:
            with s.open(REMOTE+'/transport.json','w') as f:f.write(json.dumps({k:transport[k] for k in ('src_port','src_addr')}))
        print(command(c,'/venv/main/bin/python '+REMOTE+'/worker.py launch'))
def watch():
    DEST.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+7200
    key=json.loads((BASE/'temporary_transfer_key.json').read_text())
    while time.monotonic()<deadline:
        with connect(rental(63415361)) as c:
            state=json.loads(command(c,'cat '+REMOTE+'/status.json'));save('old_pull_status.json',state)
            print(json.dumps({k:v for k,v in state.items() if k!='error'}),flush=True)
            if state['stage']=='failed':raise RuntimeError(state['error'])
            if state['stage']=='ready_for_download':
                if not (BASE/'temporary_transfer_key_removed.json').exists():
                    keys.delete_ssh_key(client(),key['id']);save('temporary_transfer_key_removed.json',dict(id=key['id'],utc=time.time()))
                archive=DEST/'old_research_selected.tar.zst';tmp=archive.with_suffix('.partial')
                offset=tmp.stat().st_size if tmp.exists() else 0
                assert shutil.disk_usage(DEST).free>state['bytes']-offset+2*2**30
                # A 16-request / 2MiB-window stream was latency-limited between
                # Japan and the laptop. Bound buffers while keeping ~4MiB of
                # reads in flight; the SSH receive window can hold up to64MiB.
                with paramiko.SFTPClient.from_transport(c.get_transport(),window_size=64*2**20,max_packet_size=256*1024) as s,s.open(REMOTE+'/old_research_selected.tar.zst','rb') as src,tmp.open('ab') as out:
                    src.seek(offset);src.prefetch(file_size=state['bytes'],max_concurrent_requests=128)
                    last=time.monotonic()
                    while b:=src.read(4*2**20):
                        out.write(b);offset+=len(b)
                        if time.monotonic()-last>15:
                            save('old_pull_status.json',dict(stage='downloading',bytes=offset,total_bytes=state['bytes'],utc=time.time()));last=time.monotonic()
                assert tmp.stat().st_size==state['bytes']
                with tmp.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==state['sha256']
                rows={};manifest=None
                with tmp.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,tarfile.open(fileobj=z,mode='r|') as tar:
                    for member in tar:
                        assert member.isfile() and not member.name.startswith('/') and '..' not in Path(member.name).parts
                        with tar.extractfile(member) as data:
                            if member.name=='RETENTION_MANIFEST.json':manifest=json.load(data)
                            else:rows[member.name]=dict(bytes=member.size,sha256=hashlib.file_digest(data,'sha256').hexdigest())
                assert manifest and len(rows)==state['files']
                for row in manifest['files']:assert rows[row['path']]=={k:row[k] for k in ('bytes','sha256')}
                tmp.replace(archive);(DEST/'verified.json').write_text(json.dumps({**state,'stage':'archive_verified','verified_utc':time.time()},indent=2))
                (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2));save('old_pull_status.json',dict(stage='archive_verified',bytes=state['bytes'],files=len(rows),utc=time.time()))
                print('Archive and every member verified. Source instance retained.',flush=True);return
        time.sleep(30)
    raise TimeoutError('Archive deadline reached; no source removed')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['deploy','watch','launch','key-shape','forwarded']);a=p.parse_args()
    if a.action=='key-shape':
        x=keys.show_ssh_keys(client())
        print(json.dumps(dict(type=type(x).__name__,fields=list(x) if isinstance(x,dict) else None,rows=[{k:(v if k=='id' else str(v)[-45:] if k in ('name','label') else type(v).__name__) for k,v in r.items()} for r in x] if isinstance(x,list) else None)))
    elif a.action=='forwarded':
        from scripts.forward_arena_agent import ArenaAgent
        key=json.loads((BASE/'temporary_transfer_key.json').read_text())
        if not (BASE/'temporary_transfer_key_removed.json').exists():
            keys.delete_ssh_key(client(),key['id']);save('temporary_transfer_key_removed.json',dict(id=key['id'],utc=time.time()))
        with connect(rental(63415361)) as c:
            with c.open_sftp() as s:s.put('scripts/pull_old_research_selected.py',REMOTE+'/worker.py')
            # SDK storage.copy(..., dst_id=None) ONLY provisions the host's rsync
            # endpoint and returns src_addr/src_port. It cannot send payload to
            # this laptop: no destination host/port exists in this request.
            # The actual copy is executed by worker.py with --files-from, after
            # a mandatory dry-run verifies exactly 5,748,924,837 selected bytes.
            transport=storage.copy(client(),'C.61054688',None,'/root/liars_poker/','local-selection')
            while isinstance(transport,str):transport=json.loads(transport)
            assert transport.get('success')
            with c.open_sftp() as s:
                with s.open(REMOTE+'/transport.json','w') as f:f.write(json.dumps({k:transport[k] for k in ('src_port','src_addr')}))
            agent=ArenaAgent();ch=c.get_transport().open_session();ch.request_forward_agent(agent.handle)
            ch.exec_command('/venv/main/bin/python -u '+REMOTE+'/worker.py')
            with (BASE/'forwarded_pull.log').open('ab',buffering=0) as log:
                while not ch.exit_status_ready():
                    if ch.recv_ready():log.write(ch.recv(65536))
                    if ch.recv_stderr_ready():log.write(ch.recv_stderr(65536))
                    time.sleep(.1)
                while ch.recv_ready():log.write(ch.recv(65536))
                while ch.recv_stderr_ready():log.write(ch.recv_stderr(65536))
            assert ch.recv_exit_status()==0,'Selected archival pull failed; see forwarded_pull.log'
        watch()
    elif a.action=='deploy':deploy()
    elif a.action=='watch':watch()
    else:
        with (BASE/'old_transfer_manager.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.manage_old_research_transfer','watch'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(pid=child.pid)))
