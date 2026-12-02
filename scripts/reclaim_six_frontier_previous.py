"""Reclaim only the superseded2478 image; preserve the study's immutable2580."""
import argparse,json,shutil,os
from pathlib import Path
from scripts.pbs_six_frontier_study import OUT,SOURCE,atomic
from scripts.pbs_direct_checkpoint import digest,durable_json

def main(apply=False):
    protected=SOURCE.resolve();root=protected.parent
    target=(root/'update_00002478_1796078456064603386').resolve()
    assert target.parent==root and target!=protected
    pointer=json.loads((root/'LATEST.json').read_text())
    assert (root/pointer['generation']).resolve()==protected
    source_meta=json.loads((protected/'manifest.json').read_text())
    assert source_meta['iteration']==2580 and source_meta['policy']['complete']
    assert digest(protected/'manifest.json')=='714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01'
    assert (protected/'frames.bin').stat().st_size==source_meta['frames_bytes']
    assert digest(protected/'solver.pt')==source_meta['solver_sha256']
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes()
        except OSError:continue
        if str(target).encode() in cmd:raise RuntimeError(f'Process references old image: {path}')
    if not target.exists():print(json.dumps(dict(already_absent=str(target))));return
    old=json.loads((target/'manifest.json').read_text());assert old['iteration']==2478
    size=sum(p.stat().st_size for p in target.rglob('*') if p.is_file())
    report=dict(target=str(target),gib=size/2**30,protected=str(protected),protected_iteration=2580,
        source_manifest_sha256=digest(protected/'manifest.json'),apply=apply)
    print(json.dumps(report))
    if not apply:return
    atomic(OUT/'retired_2478_manifest.json',old)
    atomic(OUT/'retired_2478_pointer.json',pointer)
    # The fallback image is being deliberately retired; latest remains2580.
    pointer.pop('previous',None);durable_json(root/'LATEST.json',pointer)
    shutil.rmtree(target)
    assert protected.exists() and digest(protected/'manifest.json')==report['source_manifest_sha256']
    report['free_gib_after']=shutil.disk_usage(root).free/2**30;atomic(OUT/'reclaimed_2478.json',report)
    print(json.dumps(report))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();main(a.apply)
