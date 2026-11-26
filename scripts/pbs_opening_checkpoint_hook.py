"""One-shot checkpoint migration at the evaluator's next torch.load boundary."""
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time
import types


class CheckpointOpeningBanks:
    def __reduce__(self):
        return checkpoint_and_pause, ()


def checkpoint_and_pause():
    import torch
    import zstandard as zstd
    root=Path('artifacts/pbs_own_d1_20261119');out=root/'preserved_openings';out.mkdir(exist_ok=True)
    result=dict(pid=os.getpid(),banks={},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    def status(**kw):
        row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
        temp=root/'preservation_status.tmp';temp.write_text(json.dumps(row));temp.replace(root/'preservation_status.json')
        print(json.dumps(row),flush=True)
    try:
        generators=[g for g in gc.get_objects() if isinstance(g,types.GeneratorType)
                    and g.gi_code.co_name=='target' and g.gi_code.co_filename.endswith('run_pbs_general_d1.py') and g.gi_frame]
        for g in generators:
            local=g.gi_frame.f_locals
            if 'bank' not in local:continue
            tag,bank=local['tag'],local['bank'];folder=out/tag;folder.mkdir(exist_ok=True)
            meta=dict(topology=bank.topology,edges=bank.edges,seconds=bank.seconds,raw_beliefs=bank.raw_beliefs,
                      draws=local['ds'],identity=local['identity'])
            torch.save(meta,folder/'metadata.pt')
            arrays={}
            for name in ('mean','sampled','belief'):
                a=getattr(bank,name);assert a.device.type=='cpu' and a.is_contiguous()
                view=memoryview(a.numpy()).cast('B');digest=hashlib.sha256()
                final=folder/(name+'.zst');temp=folder/(name+'.zst.tmp')
                status(kind='preserving_opening',target=tag,array=name,raw_bytes=len(view))
                with temp.open('wb') as raw:
                    with zstd.ZstdCompressor(level=1,threads=4).stream_writer(raw,closefd=False) as writer:
                        for start in range(0,len(view),16<<20):
                            if shutil.disk_usage(out).free<8*2**30:raise RuntimeError('8 GiB disk reserve during preservation')
                            chunk=view[start:start+(16<<20)];digest.update(chunk);writer.write(chunk)
                    raw.flush();os.fsync(raw.fileno())
                check=hashlib.sha256();length=0
                with temp.open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as reader:
                    while chunk:=reader.read(16<<20):check.update(chunk);length+=len(chunk)
                assert length==len(view) and check.digest()==digest.digest(), 'Lossless roundtrip failed'
                temp.replace(final)
                arrays[name]=dict(shape=list(a.shape),dtype=str(a.dtype).removeprefix('torch.'),raw_bytes=len(view),
                                  compressed_bytes=final.stat().st_size,sha256=digest.hexdigest())
                status(kind='opening_array_verified',target=tag,array=name,**arrays[name])
            inputs=[]
            counters=[]
            for att in local.get('attackers',[]):
                pop=att.population
                counters.append(dict(seat=pop.seat,observations=pop.observations,query_seconds=pop.seconds,
                                     states=len(pop.states),planned_blocks=len(pop.plans),row_blocks=len(pop.rowcache),
                                     unique_plan_inputs=len(pop.plan_inputs),behavior_histories=len(pop.probs)))
                for (r,p),(x,y,w) in pop.states.items():
                    if r:
                        plan=pop.plans.get((r,p))
                        inputs.append(dict(root=r,particle=p,seat=pop.seat,x=x,y=y,own=w,extensions=None if plan is None else plan[1]))
            torch.save(inputs,folder/'query_inputs.pt')
            (folder/'query_counters.json').write_text(json.dumps(counters,indent=2))
            (folder/'arrays.json').write_text(json.dumps(arrays,indent=2))
            result['banks'][tag]=arrays
        assert set(result['banks'])=={'HALF0','GSG','A011'}
        result['passed']=True
    except Exception as exc:
        import traceback
        result.update(passed=False,error=repr(exc),traceback=traceback.format_exc())
    finally:
        temp=out/'manifest.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(out/'manifest.json')
        gatepath=root/'optimization'/'fast_query_gate.json'
        ready=False
        if result.get('passed') and gatepath.exists():
            gate=json.loads(gatepath.read_text())
            ready=gate.get('passed') and all(hashlib.sha256((Path('scripts')/name).read_bytes()).hexdigest()==digest for name,digest in gate['code'].items())
        status(kind='opening_preservation_verified' if ready else 'paused_for_evaluator_optimization',passed=result.get('passed',False),error=result.get('error'))
        if not ready:os.kill(os.getpid(),signal.SIGSTOP)
    gatepath=root/'optimization'/'fast_query_gate.json'
    if result.get('passed') and gatepath.exists():
        gate=json.loads(gatepath.read_text())
        assert gate.get('passed')
        assert all(hashlib.sha256((Path('scripts')/name).read_bytes()).hexdigest()==digest for name,digest in gate['code'].items())
        from scripts.pbs_fast_query_population import upgrade_live
        upgraded=upgrade_live(generators,width=2)
        hook=json.loads((root/'preservation_hook.json').read_text())
        # This state is already loaded. Remove the one-shot hook from its file
        # so a later restart cannot accidentally capture the same banks again.
        shutil.copy2(hook['backup'],hook['path'])
        status(kind='optimized_evaluation_resumed',upgraded=upgraded)
        (root/'optimization'/'deployment.json').write_text(json.dumps(dict(passed=True,pid=os.getpid(),upgraded=upgraded,code=gate['code']),indent=2))
        raw=sum(a['raw_bytes'] for bank in result['banks'].values() for a in bank.values())
        compressed=sum(a['compressed_bytes'] for bank in result['banks'].values() for a in bank.values())
        report=Path('docs/experiments/showdown_rank6/2026-11-19_14-36-00_own_d1_evaluator_optimization.md')
        if report.parent.exists():
            with report.open('a',encoding='utf8') as f:
                f.write('\n\n## Preservation verified and optimized evaluator activated\n\n'
                        +time.strftime('%Y-%m-%d %H:%M UTC',time.gmtime())
                        +f': all three opening banks verified by decompressed SHA256. '
                        +f'{raw/2**30:.2f} GiB raw, {compressed/2**30:.2f} GiB compressed. '
                        +'The original worker continued in place; no opening replay or scoring restart. '
                        +'Receipt: `artifacts/pbs_own_d1_20261119/optimization/deployment.json`.\n')
    return dict(opening_preservation=result.get('passed',False))


def install():
    import torch
    root=Path('artifacts/pbs_own_d1_20261119')
    # Current job is GSG P1 index6. The next prefix load is P2 index7.
    live=json.loads((root/'status.json').read_text())
    assert live['target']=='GSG' and live.get('seat')==0 and live.get('index')==6,live
    path=root/'GSG'/'states'/'p2_0007.pt'
    backup=path.with_name(path.stem+'.before_preservation.pt')
    assert not backup.exists(), 'Hook already installed'
    shutil.copy2(path,backup)
    state=torch.load(path,map_location='cpu',weights_only=False)
    state['_checkpoint_openings']=CheckpointOpeningBanks()
    temp=path.with_suffix('.hook.tmp');torch.save(state,temp);temp.replace(path)
    (root/'preservation_hook.json').write_text(json.dumps(dict(path=str(path),backup=str(backup),pid=82989)))
    os.kill(82989,signal.SIGCONT)
    print(json.dumps(dict(hook=str(path),resumed_until_checkpoint=82989)))


if __name__=='__main__':
    # Use the importable class identity in pickle rather than __main__.
    from scripts.pbs_opening_checkpoint_hook import install
    install()
