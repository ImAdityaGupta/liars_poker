"""Read-only disk and cadence inspection after the 5v5 guard stop."""
import json
from pathlib import Path
root=Path('/root/liars_poker/artifacts/showdown_rank6_hybrid34_20261029')
run=root/'5v5-hybrid'
files=sorted(((p.stat().st_size,str(p.relative_to(root))) for p in root.rglob('*') if p.is_file()),reverse=True)
print(json.dumps(dict(largest_files=files[:18],prefix_bytes=sum(n for n,p in files if p.endswith('hybrid_prefix.pt')),prefix_files=sum(p.endswith('hybrid_prefix.pt') for n,p in files)),indent=2))
print('TRAIN LOG TAIL\n'+'\n'.join((run/'train.log').read_text().splitlines()[-28:]))
code=Path('/root/liars_poker/scripts/run_showdown_publication_loop.py').read_text()
print('CADENCE SUPPORT', 'requested_interval' in code)
for name in ('manifest.json','publication_config.json','queue_config.json'):
    p=run/name
    if p.exists():
        d=json.loads(p.read_text());d=d.get('settings',d)
        print(name, 'snapshot_iterations',d.get('snapshot_iterations'))
