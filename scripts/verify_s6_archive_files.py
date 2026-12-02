"""Bounded-memory, full-file verification of an archive restored from Vast."""
import argparse,hashlib,json,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--sizes-only',action='store_true');a=p.parse_args()
    expected=json.loads(a.manifest.read_text());out=a.directory.parent;started=time.time()
    if a.sizes_only:
        count=0;present=0
        for row in expected['files']:
            try:n=(a.directory/row['path']).stat().st_size
            except FileNotFoundError:n=0
            count+=int(n==row['bytes']);present+=min(n,row['bytes'])
        print(json.dumps(dict(files=count,total_files=len(expected['files']),bytes=present,total_bytes=expected['bytes'])));return
    if (a.directory/'MANIFEST.json').exists():
        with (a.directory/'MANIFEST.json').open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        with a.manifest.open('rb') as f:assert actual==hashlib.file_digest(f,'sha256').hexdigest(),'Archive catalog differs'
    else:raise FileNotFoundError(a.directory/'MANIFEST.json')
    for i,row in enumerate(expected['files']):
        path=a.directory/row['path'];assert path.is_file() and path.stat().st_size==row['bytes'],row['path']
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256'],row['path']
        (out/'restore_hash_progress.json').write_text(json.dumps(dict(files=i+1,total=len(expected['files']),seconds=time.time()-started)))
    result=dict(stage='all_restored_files_hash_verified',files=len(expected['files']),bytes=expected['bytes'],utc=time.time(),seconds=time.time()-started,
                note='Full bytes verified after storage round trip. CUDA policy/resume smoke is a separate gate; sources retained.')
    (out/'restore_verified.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
