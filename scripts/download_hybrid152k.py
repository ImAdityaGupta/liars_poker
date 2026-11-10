"""Bounded-memory resumable download, followed by full member verification."""
import json, os, sys, time
from pathlib import Path
import paramiko
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.archive_hybrid152k import verify

out=Path(__file__).resolve().parents[1]/'artifacts/hybrid152k_backup_20261110'
out.mkdir(parents=True,exist_ok=True)
remote='/root/liars_poker/archive_receipts/hybrid152k_20261110.tar.zst'
dest=out/Path(remote).name
for attempt in range(30):
    client=paramiko.SSHClient();client.load_system_host_keys();client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:
        client.connect('ssh7.vast.ai',port=39150,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),timeout=30)
        client.get_transport().set_keepalive(30)
        with client.open_sftp() as sftp:
            with sftp.open(remote+'.json') as f:receipt=json.load(f)
            dest.with_suffix(dest.suffix+'.json').write_text(json.dumps(receipt,indent=2))
            partial=dest.with_suffix(dest.suffix+'.partial')
            if not dest.exists():
                offset=partial.stat().st_size if partial.exists() else 0
                assert offset<=receipt['bytes']
                with sftp.open(remote,'rb') as src,partial.open('ab') as dst:
                    src.seek(offset);src.prefetch(receipt['bytes'],max_concurrent_requests=128)
                    tick=time.monotonic()
                    while offset<receipt['bytes']:
                        b=src.read(min(2**20,receipt['bytes']-offset))
                        if not b:raise EOFError('Transfer ended early')
                        dst.write(b);offset+=len(b)
                        if time.monotonic()-tick>15:
                            dst.flush();tick=time.monotonic()
                            print(json.dumps(dict(bytes=offset,total=receipt['bytes'])),flush=True)
                os.replace(partial,dest)
        result=verify(dest,receipt)
        dest.with_suffix(dest.suffix+'.verified.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True);break
    except Exception as e:
        print(f'Attempt {attempt+1}: {type(e).__name__}: {e}',flush=True)
        time.sleep(10)
    finally:client.close()
else:raise RuntimeError('Download retries exhausted')
