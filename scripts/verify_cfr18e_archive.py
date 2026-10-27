"""Verify and extract the paused 18e archive into an isolated laptop directory."""
import argparse
import hashlib
import json
import sys
import tarfile
from pathlib import Path


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    ap.add_argument('--destination',type=Path,required=True)
    a=ap.parse_args()
    meta=json.loads(a.archive.with_suffix(a.archive.suffix+'.json').read_text())
    assert a.archive.stat().st_size==meta['bytes']
    assert sha(a.archive)==meta['sha256'],'Archive SHA256 mismatch'
    print('Archive size and SHA256 verified.',flush=True)
    dest=a.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(a.archive,'r:gz') as tar:
        for member in tar:
            assert member.isfile(),member.name
            target=(dest/member.name).resolve()
            assert target.is_relative_to(dest),member.name
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as source,target.open('wb') as output:
                for block in iter(lambda:source.read(8*1024*1024),b''):output.write(block)
    run=dest/'artifacts/cfr18e_ramp8m_20261027'
    manifest=json.loads((run/'archive_manifest.json').read_text())
    for item in manifest['files']:
        p=dest/item['path']
        assert p.stat().st_size==item['bytes'],item['path']
        assert sha(p)==item['sha256'],item['path']
    # Load the copied playable policy with the laptop's implementation.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from liars_poker.serialization import load_policy
    from liars_poker.infoset import InfoSet
    best=run/'ramp8m/policy_snapshots'/manifest['best_o4']['snapshot']/'average_policy'
    policy,spec=load_policy(str(best));assert spec.allow_exact
    row=policy.action_probs(InfoSet(0,(1,2),()))
    assert abs(sum(row.values())-1)<1e-6
    result=dict(verified=True,archive_sha256=meta['sha256'],verified_files=len(manifest['files']),
        best_policy=str(best),best_exact_exploitability=manifest['best_o4']['exploitability'],
        checkpoint=str(run/'ramp8m/latest_checkpoint.pt'),
        checkpoint_iteration=manifest['checkpoint_validation']['iteration'],
        checkpoint_restore_verified_on_vm=True,local_policy_load_verified=True)
    (a.archive.parent/'local_verification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':main()
