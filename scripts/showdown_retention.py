"""Bounded retention for completed publications; logs/scores are never removed.

Call only at a worker boundary under its existing ownership lock. Paths required
by experiments can be pinned in storage_pins.json as a list of snapshot names.
"""
import json
from pathlib import Path
import shutil
import time


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def retire(path, root, reason):
    path,root=Path(path),Path(root).resolve()
    if path.is_symlink() or not path.resolve().is_relative_to(root) or path.resolve()==root:
        raise ValueError('Unsafe retention path: '+str(path))
    with (root/'storage_retention.jsonl').open('a') as out:
        out.write(json.dumps(dict(path=str(path),reason=reason,time=time.time(),
            ready=read(path/'READY.json') if path.is_dir() else None))+'\n')
    if path.is_dir():shutil.rmtree(path)
    else:path.unlink()


def retain_neural(run, compress=True):
    from liars_poker.training.prefix_storage import collect_unused
    run=Path(run)
    snapshots=sorted(p for p in (run/'snapshots').glob('*') if p.is_dir() and (p/'READY.json').exists())
    if not snapshots:return []
    keep={snapshots[0].name,*(p.name for p in snapshots[-2:])}
    keep.update(p.name for p in (snapshots[len(snapshots)//3],snapshots[2*len(snapshots)//3]))
    rows=[read(p) for p in (run/'sampled_evaluation').glob('*/summary.json')]
    rows=[r for r in rows if 'snapshot' in r and (run/'snapshots'/r['snapshot']).exists()]
    for field in ('p_first','p_second','exploitability_estimate'):
        eligible=[r for r in rows if field in r]
        if eligible:keep.add(min(eligible,key=lambda r:r[field])['snapshot'])
    keep.update(read(run/'storage_pins.json').get('snapshots',[]))
    # Never discard a publication that has not yet been scored.
    scored={r['snapshot'] for r in rows}
    keep.update(p.name for p in snapshots if p.name not in scored)
    for p in snapshots:
        if p.name not in keep:retire(p,run,'superseded neural publication; scores retained')
        elif compress and (p/'average_policy/hybrid_prefix.pt').exists():
            convert_prefix(p/'average_policy',run/'.policy_components')
    collect_unused(run/'.policy_components')
    return sorted(keep)


def convert_prefix(policy, store):
    import torch
    from liars_poker.training.prefix_storage import FORMAT, load_prefix, save_prefix
    policy=Path(policy)
    state=torch.load(policy/'hybrid_prefix.pt',map_location='cpu',weights_only=True)
    if state.get('storage')==FORMAT:return
    # Preserve the identity used by existing sampled score streams.
    from liars_poker.eval.neural_snapshot_queue import fingerprint
    old_identity=fingerprint(policy)
    save_prefix(policy,state,store=store)
    restored=load_prefix(policy)
    assert all(torch.equal(a,b) for a,b in zip(state['average'],restored['average']))
    import hashlib
    names=('metadata.json','blobs.npz','hybrid_prefix.pt')
    hashes={}
    for name in names:
        if (policy/name).exists():
            digest=hashlib.sha256()
            with (policy/name).open('rb') as f:
                while block:=f.read(8*2**20):digest.update(block)
            hashes[name]=digest.hexdigest()
    identity=dict(legacy_fingerprint=old_identity,files=hashes)
    temp=policy/'prefix_identity.json.tmp';temp.write_text(json.dumps(identity));temp.replace(policy/'prefix_identity.json')


def retain_meta(root):
    """Keep final candidates/attackers and latest seat checkpoints for extension."""
    from liars_poker.training.prefix_storage import collect_unused
    root=Path(root)
    solves=sorted(p for p in (root/'solves').glob('*') if p.is_dir())
    latest={}
    for p in solves:
        if p.name.startswith(('p1_','p2_')):latest[p.name[:2]]=p.name
    for p in solves:
        done=read(p/'complete.json')
        policies=sorted(q for q in p.glob('policy_*') if q.is_dir() and (q/'READY.json').exists())
        # Extensions deliberately keep their 4k comparison as well as final8k.
        keep={Path(done['policy']).name} if done else {q.name for q in policies[-2:]}
        keep.update(read(p/'storage_pins.json').get('policies',[]))
        for q in policies:
            if q.name not in keep:retire(q,root,'superseded meta intermediate')
        if done:
            for q in p.glob('policy_*.tar.zst*'):
                if q.name.split('.')[0] not in keep:retire(q,root,'superseded archived intermediate')
            if p.name not in latest.values():
                for q in p.glob('checkpoint*'):
                    if q.is_file():retire(q,root,'completed solve; final playable policy retained')
    collect_unused((root/'baseline').resolve().parent/'.policy_components')
    result=dict(time=time.time(),free_gib=shutil.disk_usage(root).free/2**30,
                target_free_gib=100,warning_below_gib=30)
    (root/'storage_status.json').write_text(json.dumps(result,indent=2))
    return result
