"""Start one CPU-only export beside the existing old-GPU evaluation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from scripts.pbs_direct_checkpoint import durable_json

ROOT=Path('/root/liars_poker/artifacts/pbs_six_duel_20261201')
SOURCE=Path('/root/liars_poker/artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/restart/update_00002580_1796081460544674539')
SHA='714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01'

def main():
    ROOT.mkdir(exist_ok=True)
    if (ROOT/'source2580/export_verified.json').exists():
        print(json.dumps(dict(stage='already_exported')));return
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().split(b'\0')
        except OSError:continue
        if b'scripts.prepare_six_duel_export' in args:
            print(json.dumps(dict(stage='already_exporting',pid=int(p.parent.name))));return
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='')
    with (ROOT/'export.log').open('ab',buffering=0) as f:
        child=subprocess.Popen([sys.executable,'-u','-m','scripts.prepare_six_duel_export',
            '--source',str(SOURCE),'--destination',str(ROOT/'source2580'),'--sha',SHA],
            stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=env)
    row=dict(stage='exporting',pid=child.pid);durable_json(ROOT/'export_launch.json',row)
    print(json.dumps(row))

if __name__=='__main__':main()
