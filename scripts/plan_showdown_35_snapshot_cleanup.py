"""Read-only exact proposal: keep 2,500-update grid, first and last two policies."""
import json
from pathlib import Path
ROOT=Path('/root/liars_poker/artifacts/showdown_rank6_hybrid34_20261029').resolve()
result=[]
for name in ('5v3-hybrid','3v5-hybrid'):
    run=ROOT/name
    assert (run/'latest_checkpoint.pt.zst').exists()
    snapshots=sorted((run/'snapshots').glob('*i'))
    keep={snapshots[0].name,*[p.name for p in snapshots[-2:]]}
    keep.update(p.name for p in snapshots if int(p.name[:-1])%2500==0)
    # Best recorded policies at the paused run are latest26k and28k; both retained.
    proposed=[]
    for p in snapshots:
        if p.name not in keep:
            files=list(p.rglob('*'))
            proposed.append(dict(path=str(p),bytes=sum(f.stat().st_size for f in files if f.is_file())))
    result.append(dict(game=name,keep=sorted(keep),remove=proposed,
                       bytes=sum(x['bytes'] for x in proposed)))
print(json.dumps(result))
