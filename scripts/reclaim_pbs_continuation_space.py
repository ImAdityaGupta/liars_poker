"""One-time deletion of the five explicitly user-approved obsolete artifacts."""
from pathlib import Path
import json
import os
import shutil
import time
from scripts.pbs_continuation_study import LAB,OUT,atomic

RELATIVE=[
 'matrix_blocks_20261123/block_M_H152/opening_checkpoint.pt',
 'five_search_20261124/opening_attacker/opening4ply_plus1m_p1.raw',
 'five_search_20261124/opening_attacker/opening4ply_plus1m_bounds1.raw',
 'five_search_20261124/opening_attacker/opening4ply_p1.raw',
 'five_search_20261124/opening_attacker/opening4ply_bounds1.raw']

def main():
    expected={str((LAB/p).resolve()) for p in RELATIVE}
    for p in expected:assert Path(p).is_relative_to(LAB.resolve())
    readers=[]
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():continue
        try:
            for fd in (proc/'fd').iterdir():
                try:target=os.readlink(fd)
                except OSError:continue
                if target in expected:readers.append(dict(pid=int(proc.name),path=target))
            maps=(proc/'maps').read_text()
            for target in expected:
                if target in maps:readers.append(dict(pid=int(proc.name),mapped=target))
        except OSError:pass
    assert not readers,readers
    before=shutil.disk_usage(LAB).free;removed=[]
    for name in RELATIVE:
        p=(LAB/name).resolve()
        if not p.exists():continue
        assert p.is_file() and not p.is_symlink()
        stat=p.stat();removed.append(dict(path=str(p),bytes=stat.st_size,mtime=stat.st_mtime));p.unlink()
    result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),authorization='User: Yes, delete these obsolete artifacts',
        removed=removed,bytes_removed=sum(r['bytes'] for r in removed),free_before=before,free_after=shutil.disk_usage(LAB).free)
    atomic(OUT/'disk_reclamation.json',result);print(json.dumps(result))

if __name__=='__main__':main()
