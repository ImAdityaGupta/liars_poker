"""Keep committed production progress; change only DMA buffer lifetime."""
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from scripts.pbs_six_common import ROOT,OUT,atomic,sha

def main():
    folder=OUT/'production_uniform6_10m_v1'
    receipt=json.loads((folder/'launch.json').read_text())
    proc=Path(f"/proc/{receipt['pid']}/cmdline")
    if proc.exists() and proc.read_bytes():raise RuntimeError('Production is still alive')
    trace=json.loads((folder/'trace.json').read_text())
    assert len(trace['records'])==432 and len(trace['growth'])==16
    assert json.loads((OUT/'prefetch_parity.json').read_text())['passed']
    previous=Path(receipt['cwd'])
    frozen=previous.parent/'production_uniform6_10m_speed_v4'
    if frozen.exists():raise RuntimeError('Review existing deployment before reusing')
    shutil.copytree(previous,frozen,symlinks=True)
    file='scripts/pbs_state_prefetch.py'
    shutil.copy2(ROOT/file,frozen/file)
    manifest=json.loads((frozen/'source_manifest.json').read_text())
    manifest['files'][file]=sha(frozen/file)
    archive=frozen.with_suffix('.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=3) as tar:
        for name in manifest['files']:tar.add(frozen/name,arcname=name,recursive=False)
    manifest.update(source_sha256=sha(archive),bytes=archive.stat().st_size,
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(frozen/'source_manifest.json',manifest)
    for name,digest in manifest['files'].items():assert sha(frozen/name)==digest,name
    atomic(folder/'launch_before_speed_v4.json',receipt)
    transition=dict(committed_updates=432,growth_stages=16,trace_sha256=sha(folder/'trace.json'),
        old_runtime=str(previous),new_runtime=str(frozen),source_sha256=manifest['source_sha256'],
        reason='Release consumed prefetch buffers and views before growing allocation; unchanged arithmetic')
    atomic(folder/'speed_transition_v4.json',transition)
    (folder/'STOP').unlink(missing_ok=True)
    with Path(receipt['log']).open('ab',buffering=0) as log:
        p=subprocess.Popen(receipt['command'],cwd=frozen,stdin=subprocess.DEVNULL,
                           stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt.update(pid=p.pid,cwd=str(frozen),source_sha256=manifest['source_sha256'],resumed_utc=manifest['utc'])
    atomic(folder/'launch.json',receipt)
    print(json.dumps(dict(pid=p.pid,committed_updates=432,runtime=str(frozen))))

if __name__=='__main__':main()
