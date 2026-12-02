"""Select the verified historical G0 assets, with no new policy construction."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_g0_20261201'


def main():
    backup=ROOT/'artifacts/showdown55_references_20261129'
    manifest=json.loads((backup/'manifest.json').read_text());rows=[]
    for row in manifest['files']:
        if '/matrix_refit_20261125/' not in row['path']:continue
        if '/opening_4096/' not in row['path'] and not row['path'].endswith('/refitted_M.pt'):continue
        path=backup/row['path'];assert path.stat().st_size==row['bytes']
        rows.append(dict(local=str(path),remote=row['path'],bytes=row['bytes'],sha256=row['sha256']))
    assert len(rows)==9
    for instance in (63415361,63261329):
        folder=OUT/str(instance);folder.mkdir(parents=True,exist_ok=True)
        (folder/'asset_manifest.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows))))


if __name__=='__main__':main()
