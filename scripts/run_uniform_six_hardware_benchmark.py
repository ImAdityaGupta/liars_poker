"""Bounded matched probes. Save every result; no production or rental control."""
import json
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT,atomic,sha
from scripts.inspect_uniform_six_hardware import report

def main():
    result=OUT/'hardware';result.mkdir(parents=True,exist_ok=True)
    hardware=report();atomic(result/'hardware.json',hardware)
    if not hardware['cuda'] or not hardware['nvcomp']:raise RuntimeError('CUDA/nvCOMP unavailable')
    if hardware.get('memory_max','max')!='max' and int(hardware['memory_max'])<165*2**30:
        raise RuntimeError('Actual container RAM below165GiB; unsuitable for matched full benchmark')
    base=[sys.executable,'-u','-m','scripts.benchmark_pbs_pipeline_full','--updates','6',
        '--paths','--pages','--resident','--fused-pack','--phases','--fast-cf',
        '--global-children','--stable-children','--merge-children']
    summary=dict(hardware=hardware,results=[],started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    for name,source in [('grown','benchmark_grown_topology'),('full10m','benchmark_full10m_topology')]:
        tag='hardware_'+name
        atomic(result/'status.json',dict(stage='benchmarking',tag=tag,utc=time.time()))
        started=time.monotonic()
        with (result/(name+'.log')).open('wb') as log:
            p=subprocess.run(base+['--source',source,'--tag',tag],stdout=log,stderr=subprocess.STDOUT,timeout=1200)
        row=dict(tag=tag,exit_code=p.returncode,wall_seconds=time.monotonic()-started)
        if (OUT/tag/'complete.json').exists():row['complete']=json.loads((OUT/tag/'complete.json').read_text())
        if (OUT/tag/'phases.json').exists():row['phases']=json.loads((OUT/tag/'phases.json').read_text())
        row['early_hashes']={x.name:sha(x) for x in (OUT/tag/'early').glob('*') if x.is_file()}
        summary['results'].append(row);atomic(result/'summary.json',summary)
        if p.returncode:raise RuntimeError(f'{tag} failed; inspect preserved log')
    atomic(result/'status.json',dict(stage='complete',utc=time.time()))

if __name__=='__main__':
    try:main()
    except BaseException as error:
        atomic(OUT/'hardware'/'status.json',dict(stage='failed',error=str(error),utc=time.time()))
        raise
