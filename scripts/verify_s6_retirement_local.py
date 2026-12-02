"""Recheck existing local preservation bytes without extracting or loading tensors."""
import hashlib,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'

def main():
    rows=[];started=time.time()
    def check(path,expected,size=None):
        p=ROOT/path;assert p.is_file(),p
        if size is not None:assert p.stat().st_size==size,p
        with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
        assert actual==expected,p
        rows.append(dict(path=path,bytes=p.stat().st_size,sha256=actual))
        (OUT/'local_verification_progress.json').write_text(json.dumps(dict(files=len(rows),last=path,seconds=time.time()-started)))
    base=ROOT/'artifacts/showdown55_references_20261129'
    for r in json.loads((base/'manifest.json').read_text())['files']:
        check((base/r['path']).relative_to(ROOT).as_posix(),r['sha256'],r['bytes'])
    archives=[
        ('hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst','hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst.verified.json'),
        ('gpu_A_backup_20261129/gpu_A_selected.tar.zst','gpu_A_backup_20261129/verified.json'),
        ('showdown_compact_backup_20261103/meta/meta.tar.zst','showdown_compact_backup_20261103/meta/meta.tar.zst.verified.json'),
        ('showdown_compact_backup_20261103/forks/forks.tar.zst','showdown_compact_backup_20261103/forks/forks.tar.zst.verified.json'),
    ]
    for archive,receipt in archives:
        r=json.loads((ROOT/'artifacts'/receipt).read_text());check('artifacts/'+archive,r['sha256'],r['bytes'])
    check('artifacts/pbs_six_frontier_20261201/backup/research_backup_final.tar.zst','70a80a8de7b2d6c31fb86ffcc0dc99c14ed640fa67d03fecd686674a0f224cf9',525426775)
    evals=['pbs_six_closeout_20261201','pbs_six_duel_20261201']+[f'{prefix}/{i}' for prefix in ('pbs_six_g0_20261201','pbs_six_gadgets_20261202') for i in (63261329,63415361)]
    for folder in evals:
        d=ROOT/'artifacts'/folder;r=json.loads((d/'backup_verified.json').read_text())
        receipt=r.get('receipt',r)
        archives=list(d.rglob('reports.tar.gz'))
        assert len(archives)==1,(folder,archives)
        # Closeout uses its own receipt field; fail rather than infer a hash.
        expected=receipt.get('sha256')
        if expected is None:
            for v in r.values():
                if isinstance(v,dict) and v.get('sha256'):expected=v['sha256'];break
        assert expected,folder
        check(archives[0].relative_to(ROOT).as_posix(),expected)
    result=dict(passed=True,files=rows,utc=time.time(),seconds=time.time()-started)
    (OUT/'local_preservation_verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(files=len(rows),bytes=sum(x['bytes'] for x in rows),seconds=result['seconds'])))
if __name__=='__main__':main()
