"""Approved VM-local retention migration. Keeps scores and all final meta policies."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import sys
import time

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
from scripts.showdown_retention import retain_neural,retain_meta,convert_prefix,retire,read


def smoke(policy):
    import numpy as np
    import torch
    from scripts.showdown_four_meta_core import load,Game
    from liars_poker.eval.gpu_sampled_best_response import counter_uniforms
    g=Game(load(policy));values=[]
    for seat in (0,1):
        draws=counter_uniforms(20261102,0,32,g.k+2,seat)
        hands=torch.searchsorted(g.hand_cdf[seat],torch.as_tensor(draws[:,0].copy(),device=g.device))
        values.append(g.play_draws(hands,draws[:,1:],seat))
    return np.stack(values)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');args=parser.parse_args()
    if not args.apply:raise SystemExit('Explicit --apply required')
    import torch,numpy as np
    torch.set_num_threads(1)
    artifacts=REPO/'artifacts';root=artifacts/'showdown_2v5_meta_20261031'
    neural=artifacts/'showdown_rank6_rotation_20261028'
    if read(root/'rotation.json').get('stage')=='running':raise RuntimeError('Worker still running')
    locks=[]
    for path in (root/'rotation_owner.lock',root/'owner.lock',neural/'owner.lock'):
        lock=path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(lock)
    report=dict(started=time.time(),before_free_gib=shutil.disk_usage(root).free/2**30,neural={})
    report_path=root/'storage_migration_20261102.json'
    def announce(stage,**kw):
        report.update(stage=stage,free_gib=shutil.disk_usage(root).free/2**30,**kw)
        tmp=report_path.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(report_path)
        print(json.dumps(dict(stage=stage,free_gib=report['free_gib'],**kw)),flush=True)
    examples=[root/'baseline',root/'solves/p2_04/policy_02000']
    announce('capture_playback_reference')
    expected=[smoke(p) for p in examples]
    announce('prune_completed_meta_intermediates')
    retain_meta(root)
    # Verified transfer metadata was inspected before authorizing these stale fragments.
    migration=Path('/root/showdown_migration')
    assert read(migration/'verified.json').get('verified_files',0)>0
    for name in ('relay.tar.zst.partial','proxy.tar.zst.partial'):
        if (migration/name).exists():retire(migration/name,migration,'obsolete verified-migration transfer fragment')
    (neural/'storage_policy.json').write_text(json.dumps(dict(retention='first-latest2-best3-milestones2',lossless_components=True)))
    for run in sorted(artifacts.iterdir()):
        candidates=sorted(run.iterdir()) if run==neural else [run]
        for candidate in candidates:
            if not candidate.is_dir() or not (candidate/'snapshots').is_dir():continue
            announce('retain_and_compress_neural',run=str(candidate))
            report['neural'][str(candidate)]=retain_neural(candidate)
    # Final meta exports stay at the same paths, with shared compressed tables.
    for prefix in sorted(root.rglob('hybrid_prefix.pt')):
        announce('compress_meta_policy',policy=str(prefix.parent))
        convert_prefix(prefix.parent,root/'.policy_components')
    announce('verify_playback')
    for path,want in zip(examples,expected):
        got=smoke(path)
        np.testing.assert_array_equal(got,want)
    report['verification']='Both seats, 32 paired D1 games each, baseline and final P2 candidate: exact match; every converted table bitwise verified.'
    retain_meta(root)
    announce('complete',finished=time.time())


if __name__=='__main__':main()
