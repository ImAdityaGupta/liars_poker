"""Remove only the 14 individually approved files after all preflight checks.

No recursive deletion. Archive hashes are streamed; GPU tensors are not loaded.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import time

ROOT = Path('/root/liars_poker')
OUT = ROOT/'artifacts/pbs_storage_cleanup_20261122'
APPROVED = [
    *[f'artifacts/pbs_own_d1_20261119/preserved_openings/{tag}/{name}.zst'
      for tag in ('A011','GSG','HALF0') for name in ('belief','sampled')],
    *[f'artifacts/pbs_n006_precision_20261117/opening/{name}.npy'
      for name in ('belief','sampled')],
    'artifacts/pbs_repair_20261120/workflow_smoke/opening_resume.pt.zst',
    'artifacts/pbs_repair_20261120/workflow_smoke/opening_mean.pt.zst',
    'artifacts/pbs_repair_20261120/learned_gsg_o4096_m2048_v2/opening_resume.pt.zst',
    'archive_receipts/showdown_parked_20261030/showdown_parked.tar.zst',
    'archive_receipts/showdown_compact_20261103/meta.tar.zst',
    '/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.zst',
]
ARCHIVES = {
    APPROVED[-3]:'b419ed0d572dbeca4a3cc1e196c6f7ed38e7d8843e302ae9b42bd898729b359c',
    APPROVED[-2]:'39b1abddd1d162ca83a705eb35a7ab72787b4c3fef5bc382f9d2fa6e23c49bae',
    APPROVED[-1]:'3546ec07fdc03ac0f86d991dfdac62d5241266bfa30d55841a4d55f4b50e4b6f',
}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def digest(p):
    value=hashlib.sha256()
    with p.open('rb') as stream:
        for block in iter(lambda:stream.read(4*2**20),b''):value.update(block)
    return value.hexdigest()


def write_receipt(value):
    OUT.mkdir(exist_ok=True)
    temp=OUT/'receipt.tmp';temp.write_text(json.dumps(value,indent=2))
    temp.replace(OUT/'receipt.json')


def main(apply):
    audit=read(ROOT/'artifacts/pbs_storage_audit_20261122.json')
    expected={str(Path(group['path'])/row['path']):row
              for group in audit['candidates'] for row in group['largest']}
    local=read(ROOT/'artifacts/pbs_cleanup_local_verification_20261122.json')
    local_hashes={row['sha256']:row for row in local}
    migration=read('/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.verified.json')
    assert migration['verified'] and migration['extracted'] and migration['sha256']==ARCHIVES[APPROVED[-1]]
    receipt_path=OUT/'receipt.json'
    prior=read(receipt_path) if receipt_path.exists() else {}
    removed={r['path'] for r in prior.get('removed',[])}
    checked=[]
    for name in APPROVED:
        path=ROOT/name
        assert path.resolve()==path and not path.is_symlink(),path
        assert path.is_relative_to(ROOT) or path==Path(APPROVED[-1]),path
        if not path.exists():
            assert str(path) in removed,f'Unexpected missing approved file: {path}'
            continue
        info=path.stat();record=expected[str(path)]
        assert stat.S_ISREG(info.st_mode) and info.st_nlink==1,path
        assert info.st_size==record['bytes'],f'File changed: {path}'
        item=dict(path=str(path),bytes=info.st_size,allocated_bytes=info.st_blocks*512)
        if name in ARCHIVES:
            actual=digest(path);assert actual==ARCHIVES[name],f'Remote archive hash mismatch: {path}'
            if name!=APPROVED[-1]:
                assert actual in local_hashes and local_hashes[actual]['bytes']==info.st_size
            item['sha256']=actual
        checked.append(item)
    retire=[]
    for pid,needle in ((82989,b'run_pbs_general_d1.py'),(220711,b'queue_pbs_repair_overnight.py')):
        proc=Path(f'/proc/{pid}')
        if not proc.exists():continue
        command=(proc/'cmdline').read_bytes()
        if not command:continue
        assert needle in command,f'PID reused: {pid}'
        status=(proc/'stat').read_text().rsplit(')',1)[1].split()[0]
        assert status in ('T','t'),f'Obsolete worker is unexpectedly active: {pid}'
        retire.append(dict(pid=pid,command=command.replace(b'\0',b' ').decode()))
    result=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        authorization='User approved recommended 55.94 GiB subtotal on 2026-11-22; exclude 2v5 columns',
        before_free_gib=shutil.disk_usage(ROOT).free/2**30,checked=checked,
        obsolete_paused_workers=retire,removed=prior.get('removed',[]),state='checked')
    print(json.dumps(dict(state='checked',files=len(checked),gib=sum(r['allocated_bytes'] for r in checked)/2**30,
                          obsolete_workers=[r['pid'] for r in retire])),flush=True)
    if not apply:return
    write_receipt(result)
    for folder in ('artifacts/pbs_own_d1_20261119','artifacts/pbs_n006_precision_20261117','artifacts/pbs_repair_20261120'):
        (ROOT/folder/'RETIRED_OPENING_BANKS_20261122.json').write_text(json.dumps(dict(
            reason='Approved retirement of obsolete opening caches; scores and models retained. Rebuild caches before rerunning.',
            receipt=str(receipt_path)),indent=2))
    # These workers have been explicitly paused for the superseded campaigns.
    # Retire them before removing their old caches; never touch the live learner.
    for row in retire:os.kill(row['pid'],signal.SIGKILL)
    for item in checked:
        Path(item['path']).unlink()
        result['removed'].append(item);write_receipt(result)
    result.update(state='complete',after_free_gib=shutil.disk_usage(ROOT).free/2**30)
    write_receipt(result)
    print(json.dumps(dict(state=result['state'],removed_files=len(result['removed']),
                          free_gib=result['after_free_gib'])),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true')
    main(parser.parse_args().apply)
