"""Hash the immutable production inputs, excluding the separately verified payload."""
import hashlib,json,sys
from pathlib import Path
from scripts.pbs_transfer_ranges import BASE,REL,WORK

root=BASE/REL;rows=[];cache={};history='--history' in sys.argv
for file in sorted(root.rglob('*')):
    if not file.is_file():continue
    rel=file.relative_to(root)
    is_policy=rel.parts[0].startswith('policy_')
    if is_policy!=history or 'update_00002478_1796078456064603386' in rel.parts or file.name=='frames.bin':continue
    s=file.stat();key=(s.st_dev,s.st_ino)
    if key not in cache:
        with file.open('rb') as f:cache[key]=hashlib.file_digest(f,'sha256').hexdigest()
    rows.append(dict(path=str(rel),bytes=s.st_size,sha256=cache[key]))
WORK.mkdir(exist_ok=True,parents=True)
out=WORK/('source_history_inventory.json' if history else 'source_inventory.json');out.write_text(json.dumps(rows,indent=2))
print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows),manifest=str(out))))
