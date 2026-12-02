"""Bounded-memory, resumable, hash-verified reference download over direct SSH."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import time

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'artifacts/showdown55_references_20261129'


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()


def main(a):
    if a.inspect:
        print(json.dumps(dict(free_gib=shutil.disk_usage(ROOT).free/2**30,
                             paramiko=importlib.util.find_spec('paramiko') is not None)))
        return
    import paramiko
    DEST.mkdir(parents=True,exist_ok=True)
    client=paramiko.SSHClient();client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    client.connect(a.host,port=a.port,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),
                   look_for_keys=False,allow_agent=False,timeout=30)
    client.get_transport().set_keepalive(30)
    sftp=paramiko.SFTPClient.from_transport(client.get_transport(),window_size=32*2**20,max_packet_size=32768)
    remote='/root/liars_poker/'
    with sftp.open(remote+'artifacts/showdown55_references_20261129/manifest.json','rb') as f:
        manifest=json.loads(f.read())
    (DEST/'manifest.json').write_text(json.dumps(manifest,indent=2))
    need=sum(max(0,r['bytes']-((DEST/r['path']).with_suffix((DEST/r['path']).suffix+'.part').stat().st_size
                             if (DEST/r['path']).with_suffix((DEST/r['path']).suffix+'.part').exists() else 0))
             for r in manifest['files'] if not (DEST/r['path']).exists())
    assert shutil.disk_usage(ROOT).free > need+2*2**30, 'Insufficient laptop headroom'
    verified=[];began=time.monotonic()
    for row in manifest['files']:
        target=DEST/row['path'];target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            assert target.stat().st_size==row['bytes'] and digest(target)==row['sha256']
        else:
            part=target.with_suffix(target.suffix+'.part')
            offset=part.stat().st_size if part.exists() else 0
            assert offset<=row['bytes']
            print(json.dumps(dict(stage='download',path=row['path'],bytes=row['bytes'],resume=offset)),flush=True)
            with sftp.open(remote+row['path'],'rb') as src,part.open('ab') as dst:
                src.settimeout(60)
                # Bound prefetch and publish live byte progress; keep at most
                # 8 MiB queued while allowing enough requests to hide latency.
                while offset < row['bytes']:
                    end=min(offset+8*2**20,row['bytes'])
                    chunks=[(j,min(32768,end-j)) for j in range(offset,end,32768)]
                    for block in src.readv(chunks,max_concurrent_prefetch_requests=128):
                        dst.write(block);offset+=len(block)
                    dst.flush()
                    (DEST/'transfer_status.json').write_text(json.dumps(dict(
                        stage='copying',path=row['path'],file_bytes=offset,file_total=row['bytes'],
                        verified_files=len(verified),total_files=len(manifest['files']),
                        verified_bytes=sum(x['bytes'] for x in verified),seconds=time.monotonic()-began)))
            assert part.stat().st_size==row['bytes'] and digest(part)==row['sha256'],target
            part.replace(target)
        verified.append(row)
        status=dict(stage='copying',verified_files=len(verified),total_files=len(manifest['files']),
                    verified_bytes=sum(x['bytes'] for x in verified),seconds=time.monotonic()-began)
        (DEST/'transfer_status.json').write_text(json.dumps(status))
    # Check decompressed tensor bytes against the ORIGINAL playable-policy receipt.
    import zstandard as zstd
    arrays=0
    for receipt in DEST.rglob('complete.json'):
        rec=json.loads(receipt.read_text())
        if 'arrays' not in rec:continue
        assert digest(receipt.parent/'metadata.pt')==rec['metadata_sha256']
        for key,spec in rec['arrays'].items():
            sha=hashlib.sha256();count=0
            with (receipt.parent/f'{key}.zst').open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
                for b in iter(lambda:stream.read(8*2**20),b''):sha.update(b);count+=len(b)
            assert count==spec['bytes'] and sha.hexdigest()==spec['sha256']
            arrays+=1
    status.update(stage='verified',decompressed_arrays_verified=arrays,seconds=time.monotonic()-began,
                  utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),free_gib=shutil.disk_usage(ROOT).free/2**30)
    (DEST/'verified.json').write_text(json.dumps(status,indent=2))
    (DEST/'transfer_status.json').write_text(json.dumps(status))
    print(json.dumps(status),flush=True)
    sftp.close();client.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--inspect',action='store_true')
    p.add_argument('--host',default='154.64.230.67');p.add_argument('--port',default=20579,type=int)
    main(p.parse_args())
