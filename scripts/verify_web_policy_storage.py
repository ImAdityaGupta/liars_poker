"""Hash and CRC-check retained raw prefix archives, without loading tensors."""
import hashlib
import json
from pathlib import Path
import zipfile

BASE=Path('artifacts/showdown_web_20261030/src/artifacts/showdown_rank6_rotation_20261028')
if __name__=='__main__':
    rows=[]
    for game,step in [('2v4-hybrid',14500),('3v3-hybrid',13500),('5v2-hybrid',17000)]:
        folder=BASE/game/'snapshots'/f'{step:08d}i'/'average_policy'
        p=folder/'hybrid_prefix.pt'
        with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
        with zipfile.ZipFile(p) as z:
            assert z.testzip() is None
            tensor_bytes=sum(i.file_size for i in z.infolist() if '/data/' in i.filename)
        assert tensor_bytes>0
        row=dict(game=game,step=step,path=p.as_posix(),bytes=p.stat().st_size,sha256=sha,zip_crc_ok=True,
                 note='Raw table archive integrity checked; compressed remote representation has different bytes. Not a fresh policy-value parity test.')
        rows.append(row);print(json.dumps(row),flush=True)
    Path('artifacts/six_retirement_plan_20261201/web_raw_table_integrity_20261202.json').write_text(json.dumps(rows,indent=2))
