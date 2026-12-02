"""Relocate the archived S6 checkpoint without changing any archived file.

Run with the archived Python/CUDA packages on a suitable Linux GPU host.
The workspace must be new. Hardlinks are only for immutable checkpoint inputs;
mutable trace and runtime files are separate copies. No deletion is performed.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

TAG='production_uniform6_fixed10m_20261130'

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def prepare(archive, work):
    archive=archive.resolve();work=work.resolve()
    assert not work.exists(), 'Use a fresh workspace; existing state is never overwritten'
    source=archive/'six4685';manifest=json.loads((source/'checkpoint/manifest.json').read_text())
    assert manifest['iteration']==4685
    assert sha(source/'checkpoint/solver.pt')==manifest['solver_sha256']
    work.mkdir(parents=True);runtime=work/'runtime'
    shutil.copytree(source/'runtime',runtime)
    prod=runtime/'artifacts/pbs_uniform_six_20261129'/TAG
    shutil.copytree(source/'production',prod)
    shutil.copy2(source/'checkpoint/environment.pt',prod/'environment.pt')
    gen=prod/'restart/archive4685';gen.mkdir(parents=True)
    for name in ('frames.bin','solver.pt','environment.pt','manifest.json'):
        src=source/'checkpoint'/name;dst=gen/name
        if src.stat().st_dev==gen.stat().st_dev:os.link(src,dst)
        else:shutil.copy2(src,dst)
    (prod/'restart/LATEST.json').write_text(json.dumps(dict(generation='archive4685',manifest_sha256=sha(gen/'manifest.json'),previous=None)))
    args=[sys.executable,'-u','-m','scripts.run_pbs_uniform_six','--tag',TAG,
          '--fixed-topology',str(prod/'fixed_topology'),'--extra-edges','10000000',
          '--growth-stages','0','--updates','8192','--target-nodes','1200000',
          '--max-batch','64','--host-gib','170','--pool-gib','192',
          '--raw-children','--raw-child-limit','1073741824','--fast-storage',
          '--fast-children','--fast-readonly','--fast-paths','--child-pages',
          '--resident-averages','--fused-pack','--fast-cf','--global-children',
          '--stable-children','--merge-children','--fast-calls',
          '--checkpoint-seconds','3000','--checkpoint-recovery','replay','--resume',
          '--online-average','--average-chunk','134217728','--average-gib','70',
          '--checkpoint-max-tail','128']
    info=dict(archive=str(archive),workspace=str(work),runtime=str(runtime),production=str(prod),
              command=args,source_manifest_sha256=sha(gen/'manifest.json'),created=time.time())
    (work/'restore.json').write_text(json.dumps(info,indent=2))
    import shlex
    (work/'resume.sh').write_text('#!/bin/sh\nset -eu\ncd '+shlex.quote(str(runtime))+'\nexport LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}\nexec '+shlex.join(args)+' "$@"\n')
    return info

def main():
    p=argparse.ArgumentParser();p.add_argument('archive',type=Path);p.add_argument('workspace',type=Path)
    p.add_argument('--smoke',action='store_true');a=p.parse_args();info=prepare(a.archive,a.workspace)
    print(json.dumps(info),flush=True)
    if a.smoke:
        assert shutil.disk_usage(a.workspace).free>210*2**30,'Need 210 GiB for isolated save plus margin'
        env=os.environ.copy();env['LD_LIBRARY_PATH']='/usr/lib/x86_64-linux-gnu:'+env.get('LD_LIBRARY_PATH','')
        started=time.time()
        with (a.workspace/'resume.log').open('w') as log:
            subprocess.run(info['command']+['--pause-after-update','4686'],cwd=info['runtime'],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        prod=Path(info['production']);status=json.loads((prod/'status.json').read_text())
        assert status['stage']=='paused_at_committed_update' and status['update']==4686,status
        (a.workspace/'resume_passed.json').write_text(json.dumps(dict(passed=True,source_update=4685,saved_update=4686,seconds=time.time()-started),indent=2))

if __name__=='__main__':main()
