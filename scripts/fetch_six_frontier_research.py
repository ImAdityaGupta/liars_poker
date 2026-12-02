"""Download and stream-verify the compact research backup without extraction."""
from pathlib import Path
import hashlib,json,tarfile,argparse,inspect
import paramiko,zstandard as zstd

DEST=Path(__file__).resolve().parents[1]/'artifacts/pbs_six_frontier_20261201/backup'
REMOTE='/root/liars_poker/artifacts/pbs_six_frontier_20261201'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(8*2**20):h.update(block)
    return h.hexdigest()

def main(final=False):
    DEST.mkdir(parents=True,exist_ok=True)
    stem='research_backup_final' if final else 'research_backup'
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect('84.216.160.221',port=40084,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),
        look_for_keys=False,allow_agent=False,timeout=25)
    s=c.open_sftp()
    with s.open(REMOTE+f'/{stem}_receipt.json') as f:receipt=json.load(f)
    path=DEST/f'{stem}.tar.zst';temp=path.with_suffix('.tmp')
    # Bound SFTP prefetch on the memory-constrained laptop. Older Paramiko
    # releases fall back to sequential reads instead of unbounded prefetch.
    opts={'prefetch':False}
    if 'max_concurrent_prefetch_requests' in inspect.signature(s.get).parameters:
        opts={'prefetch':True,'max_concurrent_prefetch_requests':8}
    s.get(REMOTE+f'/{stem}.tar.zst',str(temp),**opts);s.close();c.close()
    assert temp.stat().st_size==receipt['bytes'] and sha(temp)==receipt['sha256']
    observed={};manifest=None
    with temp.open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream,mode='r|') as tar:
            for m in tar:
                assert m.isfile() and not m.name.startswith('/') and '..' not in Path(m.name).parts
                with tar.extractfile(m) as f:
                    if m.name==f'{stem}_manifest.json':manifest=json.load(f);continue
                    h=hashlib.sha256();n=0
                    while block:=f.read(8*2**20):h.update(block);n+=len(block)
                observed[m.name]=dict(bytes=n,sha256=h.hexdigest())
    assert manifest and len(observed)==len(manifest['files'])
    for item in manifest['files']:assert observed[item['path']]=={k:item[k] for k in ('bytes','sha256')}
    temp.replace(path);receipt.update(verified_members=len(observed),source_manifest_sha256=manifest['source_manifest_sha256'])
    (DEST/('verified_final.json' if final else 'verified.json')).write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--final',action='store_true');main(p.parse_args().final)
