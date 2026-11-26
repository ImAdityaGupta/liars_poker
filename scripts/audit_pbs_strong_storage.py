"""Read-only storage candidate inventory. Does not remove or compress files."""
import argparse, collections, json, os, shutil
from pathlib import Path


def inventory(root):
    rows=[]
    for p in root.rglob('*'):
        if p.is_file() and not p.is_symlink():
            s=p.stat();rows.append((p,s.st_dev,s.st_ino,s.st_nlink,s.st_size,s.st_blocks*512))
    return rows


def reclaim(rows):
    links=collections.Counter((r[1],r[2]) for r in rows);unique={}
    for r in rows:unique[r[1],r[2]]=r
    return sum(r[5] for k,r in unique.items() if links[k]>=r[3])


def main(a):
    root=Path(a.root);result=dict(root=str(root),free_gib=shutil.disk_usage(root).free/2**30,runs=[])
    hybrid=root/'artifacts/showdown_rank6_hybrid34_20261029'
    for run in sorted(hybrid.glob('*-hybrid')):
        snapshots=sorted((run/'snapshots').glob('*i'))
        if not snapshots:continue
        keep={snapshots[0].name,*[p.name for p in snapshots[-2:]]}
        if run.name=='5v5-hybrid':keep|={'00074000i','00152000i'}
        scores=[];available={p.name for p in snapshots}
        for p in (run/'sampled_evaluation').glob('*/summary.json'):
            try:
                score=json.loads(p.read_text());value=score.get('exploitability_estimate')
                if p.parent.name in available and value is not None:scores.append((float(value),p.parent.name))
            except (OSError,ValueError):pass
        best=min(scores) if scores else None
        if best:keep.add(best[1])
        all_rows=inventory(run);deletable=[]
        for row in all_rows:
            parts=row[0].relative_to(run).parts
            if parts[0]=='snapshots' and len(parts)>1 and parts[1] not in keep:deletable.append(row)
        result['runs'].append(dict(name=run.name,snapshots=len(snapshots),keep=sorted(keep),best_saved_score=best,
             candidate_paths=sorted({str(r[0].relative_to(run).parts[1]) for r in deletable}),
             candidate_reclaim_gib=reclaim(deletable)/2**30,
             checkpoints=[dict(path=str(p.relative_to(root)),gib=p.stat().st_size/2**30)
                          for p in run.glob('*checkpoint*') if p.is_file()],
             evaluation_example=str(next(iter((run/'sampled_evaluation').glob('*/summary.json')), ''))))
    rows=inventory(root/'archive_receipts')
    result['archives']=[dict(path=str(r[0].relative_to(root)),gib=r[4]/2**30) for r in rows if r[4]>100*2**20]
    Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default='/root/liars_poker');p.add_argument('--out',required=True)
    main(p.parse_args())
