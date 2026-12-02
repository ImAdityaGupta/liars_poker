"""Export only source, frozen game, and topology for hardware timing probes."""
import io
import json
from pathlib import Path
import tarfile
import time
from scripts.pbs_six_common import ROOT,OUT,sha,atomic

def main():
    source=OUT/'production_uniform6_10m_v1'
    launch=json.loads((source/'launch.json').read_text())
    runtime=Path(launch['cwd'])
    manifest=json.loads((runtime/'source_manifest.json').read_text())
    target=OUT/'hardware_benchmark_input.tar.gz'
    def blob(tar,name,value):
        b=json.dumps(value).encode();info=tarfile.TarInfo(name);info.size=len(b)
        tar.addfile(info,io.BytesIO(b))
    with tarfile.open(target,'w:gz',compresslevel=1) as tar:
        for name in manifest['files']:
            tar.add(runtime/name,arcname=name,recursive=False)
        # Current harnesses only; frozen solver files above are not replaced.
        for name in ('benchmark_pbs_pipeline_full.py','run_uniform_six_hardware_benchmark.py',
                     'inspect_uniform_six_hardware.py'):
            if (ROOT/'scripts'/name).exists():
                tar.add(ROOT/'scripts'/name,arcname='scripts/'+name,recursive=False)
        tar.add(source/'environment.pt',arcname='artifacts/pbs_uniform_six_20261129/benchmark_grown_topology/environment.pt')
        for tag,original,stages in [('benchmark_grown_topology',source,11),
                                   ('benchmark_full10m_topology',OUT/'full69_growth_stress_v1',None)]:
            record=json.loads((original/'trace.json').read_text())
            growth=record.get('growth',[])[:stages]
            prefix='artifacts/pbs_uniform_six_20261129/'+tag+'/'
            blob(tar,prefix+'trace.json',dict(identity=record['identity'],growth=growth,
                records=[],committed_bytes=0,checkpoint=None,benchmark_topology_only=True,
                original_trace_sha256=sha(original/'trace.json')))
            for g in growth:
                if 'file' in g:tar.add(original/g['file'],arcname=prefix+g['file'],recursive=False)
            tar.add(source/'environment.json',arcname=prefix+'environment.json',recursive=False)
            if tag!='benchmark_grown_topology':
                info=tarfile.TarInfo(prefix+'environment.pt');info.type=tarfile.SYMTYPE
                info.linkname='../benchmark_grown_topology/environment.pt';tar.addfile(info)
    receipt=dict(bytes=target.stat().st_size,sha256=sha(target),runtime=str(runtime),
                 created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    atomic(target.with_suffix('.json'),receipt);print(json.dumps(receipt))

if __name__=='__main__':main()
