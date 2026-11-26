"""Expose frozen finite-cycle policies to the common evaluator, with hashes."""
import hashlib,json,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

for cycle in (0,1):
    src=LAB/'matrix_cycles'/f'policy_{cycle:02d}.pt'
    dst=LAB/f'matrix_cycle{cycle+1:02d}_211121.pt'
    expected=sha(src)
    if dst.exists():assert sha(dst)==expected,'Existing candidate differs; do not overwrite'
    else:shutil.copyfile(src,dst)
    assert sha(dst)==expected
    record=dict(source=str(src.relative_to(ROOT)),candidate=str(dst.relative_to(ROOT)),sha256=expected)
    dst.with_suffix('.source.json').write_text(json.dumps(record,indent=2))
    print(json.dumps(record),flush=True)
