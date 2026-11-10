"""Validate the native-copy reference and its self-contained component hashes."""
import hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pbs55_runtime import Opponent55,REFERENCE
from scripts.run_pbs30 import atomic_json

def main():
    ready=json.loads((REFERENCE.parent/'READY.json').read_text())
    # Loading validates every decompressed table against its SHA256 manifest.
    opponent=Opponent55(device='cpu')
    files=[]
    for p in sorted(REFERENCE.rglob('*')):
        if not p.is_file():continue
        h=hashlib.sha256()
        with p.open('rb') as f:
            while b:=f.read(8*2**20):h.update(b)
        files.append(dict(path=str(p.relative_to(REFERENCE)),bytes=p.stat().st_size,sha256=h.hexdigest()))
    record=dict(verified=True,source_instance=55757575,
        source='artifacts/showdown_rank6_hybrid34_20261029/5v5-hybrid/snapshots/00074000i',
        method='Vast native instance copy; prefix decompression hashes and policy load checked',
        ready=ready,files=files,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic_json(REFERENCE.parent/'TRANSFER_VERIFIED.json',record)
    print(json.dumps(dict(verified=True,files=len(files),bytes=sum(r['bytes'] for r in files),ready=ready)),flush=True)

if __name__=='__main__':main()
