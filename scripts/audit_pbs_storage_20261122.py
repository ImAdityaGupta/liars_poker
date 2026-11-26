"""Read-only storage audit; never loads tensors, compresses, or removes files."""
import collections
import json
import shutil
import time
from pathlib import Path


def inventory(root):
    records = []
    for path in root.rglob('*'):
        if path.is_file() and not path.is_symlink():
            stat = path.stat()
            records.append((path, stat.st_dev, stat.st_ino, stat.st_nlink,
                            stat.st_size, stat.st_blocks*512))
    return records


def reclaim(records):
    links = collections.Counter((r[1], r[2]) for r in records)
    unique = {(r[1], r[2]):r for r in records}
    return sum(r[5] for key, r in unique.items() if links[key] >= r[3])


ROOT = Path('/root/liars_poker')
PATHS = [
    'artifacts/pbs_own_d1_20261119/preserved_openings',
    'artifacts/pbs_n006_precision_20261117/opening',
    'artifacts/pbs_repair_20261120/workflow_smoke',
    'artifacts/pbs_repair_20261120/learned_gsg_o4096_m2048_v2',
    'archive_receipts',
    '/root/pbs_active_transfer_20261117',
    'artifacts/showdown_2v5_meta_20261031',
    'artifacts/showdown_rank6_rotation_20261028',
]


def describe(path):
    records = inventory(path)
    by_child = collections.defaultdict(list)
    for row in records:
        by_child[row[0].relative_to(path).parts[0]].append(row)
    return dict(path=str(path), files=len(records), reclaim_gib=reclaim(records)/2**30,
        children=[dict(name=k, reclaim_gib=reclaim(v)/2**30, files=len(v))
                  for k, v in sorted(by_child.items(), key=lambda kv:reclaim(kv[1]), reverse=True)[:16]],
        largest=[dict(path=str(r[0].relative_to(path)), bytes=r[4],
                      allocated_gib=r[5]/2**30, links=r[3])
                 for r in sorted(records, key=lambda r:r[5], reverse=True)[:10]])


if __name__ == '__main__':
    result = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        free_gib=shutil.disk_usage(ROOT).free/2**30,
        candidates=[describe(ROOT/p) for p in PATHS])
    print(json.dumps(result, indent=2))
