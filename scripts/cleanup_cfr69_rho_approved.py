"""Only the Q value payloads and old hybrid snapshots approved on 26 October."""
import argparse
import json
from pathlib import Path
import re
import shutil


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--apply',action='store_true');a=ap.parse_args()
    repo=Path('/root/liars_poker').resolve()
    q=repo/'artifacts/cfr69_p2_nested_meta_20261023'
    hybrid=repo/'artifacts/cfr69_hybrid_both_20261026'
    snapshots=hybrid/'snapshots'
    keep={'00010500i','00012500i','00013500i'}
    for n in keep:assert (snapshots/n/'READY.json').is_file(),n
    assert (hybrid/'latest_checkpoint.pt.zst').is_file()
    targets=[q/f'leaf_table_p1_d1_q{i:02d}'/'values.npy' for i in range(1,10)]
    targets+=[p for p in snapshots.iterdir() if p.is_dir() and re.fullmatch(r'\d{8}i',p.name)
              and int(p.name[:-1])<13500 and p.name not in keep]
    records=[]
    for p in targets:
        assert not p.is_symlink()
        resolved=p.resolve();assert resolved.is_relative_to(repo/'artifacts')
        assert resolved!=repo/'artifacts'
        if not p.exists():continue
        if p.is_dir():
            assert p.parent.resolve()==snapshots.resolve() and p.name not in keep
            files=list(p.rglob('*'));assert not any(f.is_symlink() for f in files)
            size=sum(f.stat().st_size for f in files if f.is_file())
        else:
            assert p.name=='values.npy' and p.parent.parent.resolve()==q.resolve()
            size=p.stat().st_size
        records.append(dict(path=str(p),bytes=size,directory=p.is_dir()))
    record=repo/'artifacts/cfr69_rho_meta_20261026/approved_cleanup.json'
    result=dict(approved='Q01-Q09 values.npy only; hybrid snapshots except 10500/12500/13500',
        targets=records,total_gib=sum(r['bytes'] for r in records)/2**30,applied=False,
        free_gib_before=shutil.disk_usage(repo).free/2**30)
    record.write_text(json.dumps(result,indent=2))
    if a.apply:
        for item in records:
            p=Path(item['path'])
            if item['directory']:shutil.rmtree(p)
            else:p.unlink()
        result.update(applied=True,free_gib_after=shutil.disk_usage(repo).free/2**30)
        record.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
