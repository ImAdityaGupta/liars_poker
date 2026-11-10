"""Verify migrated state, retune resumed games, then launch the four-game queue."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker')
QUEUE=ROOT/'artifacts/showdown_rank6_rotation_20261028'
INCOMING=Path('/root/showdown_migration')
ACTIVE=['2v4-hybrid','3v3-hybrid','2v5-hybrid','5v2-hybrid']

def read(path):return json.loads(path.read_text())
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)
def digest(path):
    result=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''):result.update(block)
    return result.hexdigest()
def status(stage,**extra):
    save(INCOMING/'migration_status.json',dict(stage=stage,updated_unix=time.time(),**extra))
def run(args):subprocess.run(args,cwd=ROOT,check=True)

def main():
    status('waiting_for_transfer_and_preflight')
    while not (INCOMING/'proxy.complete').exists() or not (ROOT/'artifacts/showdown_migration_checks_20261030/passed.json').exists():
        time.sleep(5)
    archive=INCOMING/'proxy.tar.zst.partial';meta=read(INCOMING/'result.json')
    status('verifying_archive')
    assert archive.stat().st_size==meta['bytes']
    assert digest(archive)==meta['sha256'],'Archive SHA256 mismatch; source retained'
    status('restoring')
    (QUEUE/'PAUSE').touch()
    run(['tar','--zstd','-xf',str(archive),'-C',str(ROOT)])
    manifest=read(ROOT/'migration_manifest.json')
    for entry in manifest:
        path=ROOT/entry['path']
        assert path.is_relative_to(ROOT)
        assert path.stat().st_size==entry['bytes'],str(path)
        assert digest(path)==entry['sha256'],str(path)
    save(INCOMING/'verified.json',dict(sha256=meta['sha256'],verified_files=len(manifest),unix=time.time()))
    # Apply the small, tested queue extension after verifying the archived source.
    run(['tar','-xzf','/root/showdown_source_overlay.tar.gz','-C',str(ROOT)])
    for game in ('2v4-hybrid','3v3-hybrid'):
        source=QUEUE/game
        assert (source/'latest_checkpoint.pt.zst').exists()
        assert read(source/'edge_target.json')['edge_target']==8000000
        status('tuning_resumed_game',game=game)
        rows=[json.loads(line) for line in (source/'training.jsonl').read_text().splitlines() if line.strip()]
        roots=rows[-1]['roots_by_player'];output=ROOT/'artifacts/showdown_migration_checks_20261030'/game
        output.mkdir(parents=True,exist_ok=True)
        results=[]
        for batch in (4096,8192,16384):
            with (output/f'worker_{batch}.log').open('w') as log:
                result=subprocess.run([sys.executable,'-u','scripts/benchmark_showdown_checkpoint_batches.py',
                    '--source',str(source),'--output',str(output),'--batch',str(batch),'--roots',str(roots[0]),
                    '--roots-p2',str(roots[1]),'--updates','7'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:
                text=(output/f'worker_{batch}.log').read_text()
                if 'OutOfMemoryError' in text and results:break
                raise RuntimeError(f'{game} resume benchmark failed: {output}/worker_{batch}.log')
            results.append(read(output/f'result_{batch}.json')['summary'])
            if batch>=max(roots):break
        best=max(r['edges_per_s'] for r in results)
        chosen=min((r for r in results if r['edges_per_s']>=.97*best),key=lambda r:r['batch'])
        save(source/'warm_batch_tuning/selected.json',dict(batch=chosen['batch'],results=results,
             edge_target=8000000,machine_id=58333403))
    # Same absolute paths preserve snapshot identifiers and recipe references.
    previous=read(QUEUE/'rotation.json');queue=read(QUEUE/'active_allocations.json')
    save(INCOMING/'previous_queue.json',dict(state=previous,queue=queue))
    queue['allocations']=ACTIVE
    queue.setdefault('dispositions',{}).update({'4v2-hybrid':'Parked: 13,000 O4 + evaluation complete',
        '2v3-hybrid':'Parked: 15,000 O4 + evaluation complete','3v2':'Done for now'})
    for game in ACTIVE:queue['dispositions'].pop(game,None)
    save(QUEUE/'active_allocations.json',queue)
    save(QUEUE/'rotation.json',dict(stage='migrated',allocation=ACTIVE[0],next_index=0,visit=previous.get('visit',0)+1,
         visit_started_unix=None,visit_deadline_unix=None,error=None,updated_unix=time.time()))
    save(QUEUE/'efficiency.json',dict(tune_inference=True))
    (QUEUE/'PAUSE').unlink()
    command=f'{sys.executable} -u scripts/run_showdown_rotation.py --root {QUEUE} --visit-minutes 60 >>{QUEUE}/rotation.log 2>&1'
    run(['tmux','new-session','-d','-s','showdown_r6_rotation',command])
    games=ACTIVE+['4v2-hybrid','2v3-hybrid','3v2']
    command=f'{sys.executable} -u scripts/monitor_showdown_rotation.py --root {QUEUE} --port 18804 --visit-minutes 60 --games {" ".join(games)} >>{QUEUE}/monitor.log 2>&1'
    run(['tmux','new-session','-d','-s','showdown_r6_monitor',command])
    status('launched',active=ACTIVE,visit_minutes=60)

if __name__=='__main__':
    try:main()
    except BaseException as error:
        status('error',error=str(error));raise
