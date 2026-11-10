"""Relay common initialization via a bounded local file; verify both ends."""
import hashlib,json,time
from pathlib import Path
import paramiko
root=Path(__file__).resolve().parents[1];out=root/'artifacts/pbs55_seat_common_20261110';out.mkdir(exist_ok=True,parents=True)
remote='/root/liars_poker/artifacts/pbs55_seat_common_20261110'
def client(host,port):
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host,port=port,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),timeout=30);c.get_transport().set_keepalive(20);return c
with client('179.255.115.6',41237) as src:
    with src.open_sftp() as ftp:
        with ftp.open(remote+'/common_receipt.json') as f:receipt=json.load(f)
        path=out/'common.tar.zst';partial=out/'common.tar.zst.partial'
        if not path.exists():
            offset=partial.stat().st_size if partial.exists() else 0
            with ftp.open(remote+'/common.tar.zst','rb') as s,partial.open('ab') as f:
                s.seek(offset);s.prefetch(receipt['bytes'],max_concurrent_requests=128);tick=time.monotonic()
                while b:=s.read(2**20):
                    f.write(b);offset+=len(b)
                    if time.monotonic()-tick>10:print(json.dumps(dict(download=offset,total=receipt['bytes'])),flush=True);tick=time.monotonic()
            partial.replace(path)
        for name in ['ready.json','coefficients.json']:
            ftp.get(remote+'/'+name,str(out/name))
h=hashlib.sha256()
with path.open('rb') as f:
    while b:=f.read(2**20):h.update(b)
assert h.hexdigest()==receipt['sha256'];(out/'common_receipt.json').write_text(json.dumps(receipt,indent=2))
with client('175.155.64.241',19239) as dest:
    with dest.open_sftp() as ftp:
        try:ftp.mkdir(remote)
        except IOError:pass
        target=remote+'/common.tar.zst.partial'
        try:offset=ftp.stat(target).st_size
        except IOError:offset=0
        with path.open('rb') as f,ftp.open(target,'ab') as s:
            f.seek(offset);s.set_pipelined(True);tick=time.monotonic()
            while b:=f.read(2**20):
                s.write(b);offset+=len(b)
                if time.monotonic()-tick>10:print(json.dumps(dict(upload=offset,total=receipt['bytes'])),flush=True);tick=time.monotonic()
        ftp.rename(target,remote+'/common.tar.zst')
    _,stdout,stderr=dest.exec_command('sha256sum '+remote+'/common.tar.zst')
    assert stdout.read().decode().split()[0]==receipt['sha256']
    _,stdout,stderr=dest.exec_command('tar --zstd -xf '+remote+'/common.tar.zst -C '+remote)
    assert stdout.channel.recv_exit_status()==0,stderr.read().decode()
    print('Common initialization verified and extracted on GPU A.',flush=True)
