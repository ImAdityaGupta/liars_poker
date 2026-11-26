"""Read-only inventory of the whole research workspace, without loading tensors."""
import collections
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/root/liars_poker')
OUT = Path('/root/pbs_migration_inventory_20261117.json')
groups = collections.defaultdict(lambda: dict(bytes=0, files=0, largest=[]))
files = []
links = []
for p in sorted(ROOT.rglob('*')):
    if p.is_symlink():
        links.append(dict(path=p.relative_to(ROOT).as_posix(), target=str(p.readlink())))
        continue
    if not p.is_file():
        continue
    rel = p.relative_to(ROOT)
    size = p.stat().st_size
    item = dict(path=rel.as_posix(), bytes=size)
    files.append(item)
    key = '/'.join(rel.parts[:2]) if rel.parts[0] in ('artifacts', 'archive_receipts') else rel.parts[0]
    g = groups[key]
    g['bytes'] += size
    g['files'] += 1
    g['largest'].append(item)
for g in groups.values():
    g['largest'] = sorted(g['largest'], key=lambda x:x['bytes'], reverse=True)[:8]
data = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            root=str(ROOT), total_bytes=sum(x['bytes'] for x in files),
            groups=dict(groups), files=files, symlinks=links,
            processes=subprocess.check_output(['ps','-eo','pid,args'], text=True))
OUT.write_text(json.dumps(data, indent=2))
print(json.dumps(dict(total_gib=data['total_bytes']/2**30, files=len(files), symlinks=links,
    groups={k:dict(gib=round(v['bytes']/2**30,3), files=v['files'], largest=v['largest'][:3])
            for k,v in sorted(groups.items(), key=lambda kv:kv[1]['bytes'], reverse=True) if v['bytes']>100*2**20}), indent=2))
