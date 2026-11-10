"""Read-only inventory of historical cleanup candidates after approved backup cleanup."""
import json
from pathlib import Path
root=Path('/root/liars_poker/artifacts')
def size(path):
    return sum(p.stat().st_blocks*512 for p in path.rglob('*') if p.is_file() and not p.is_symlink())
rows=[]
for name in ('cfr69_nested_meta_20261021','cfr69_r_meta_20261024'):
    total=0; count=0
    for solve in (root/name).glob('solve*'):
        snaps=sorted(p for p in solve.glob('snapshot_*') if (p/'complete.json').exists())
        for snap in snaps[:-1]:
            if name=='cfr69_nested_meta_20261021' and snap==root/name/'solve_m02/snapshot_01000':
                continue
            total+=size(snap);count+=1
    rows.append(dict(group=name+'/intermediate_snapshots',bytes=total,count=count))
columns=list((root/'cfr69_r_meta_20261024').glob('column_*'))
rows.append(dict(group='R continuation columns',bytes=sum(size(p) for p in columns),count=len(columns)))
rows.append(dict(group='old guarded roots',bytes=size(root/'cfr69_guarded_first_response_v2_20261020/roots')))
print(json.dumps(rows,indent=2))
