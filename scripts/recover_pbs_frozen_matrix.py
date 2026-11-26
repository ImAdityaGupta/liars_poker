"""Resource-only recovery; preserve the frozen scorer and every completed game."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_frozen_matrix import ROOT,LAB,OUT
from scripts.control_pbs_leaf_study import atomic,identity,same,utc


def records(folder):
    paths=sorted(folder.rglob('records/p*.json'))
    h=hashlib.sha256()
    for path in paths:
        data=path.read_bytes();json.loads(data)
        h.update(str(path.relative_to(folder)).encode());h.update(data)
    return dict(count=len(paths),sha256=h.hexdigest())


def release():
    path=OUT/'memory_recovery_20261126.json'
    if path.exists():
        receipt=json.loads(path.read_text())
        assert receipt.get('released'),'Inspect incomplete release receipt'
        print(json.dumps(receipt),flush=True);return
    # Owners stay stopped: releasing a child must not restart an older queue.
    owners=[identity(p) for p in (342678,345006)]
    assert all(p['state'] in ('T','t') for p in owners)
    assert 'scripts.queue_pbs_m_refit_precision' in owners[0]['command']
    assert 'scripts.run_pbs_gadget_regularization' in owners[1]['command']
    specs=[(343927,'scripts.run_pbs_m_refit',LAB/'matrix_refit_20261125/refit'),
           (346379,'scripts.run_pbs_gadget_regularization',LAB/'gadget_regularization_20261125/refit')]
    workers=[];saved={}
    for pid,module,folder in specs:
        worker=identity(pid)
        assert module in worker['command'] and '--score' in worker['command']
        assert worker['state'] in ('T','t')
        assert (folder/'opening_4096/complete.json').exists()
        snapshot=records(folder);assert snapshot['count']>=384
        saved[str(folder)]=snapshot;workers.append(worker)
    scored=records(OUT/'matches');assert scored['count']==320
    receipt=dict(utc=utc(),owners=owners,workers=workers,saved=saved,matrix=scored,
        failed_status=json.loads((OUT/'status.json').read_text()),released=False,
        note='Release only obsolete stopped scorers. No files removed. Any unfinished old game may need replay on a later explicit resume.')
    atomic(path,receipt)
    for worker in workers:
        assert same(worker);os.kill(worker['pid'],signal.SIGKILL)
    for _ in range(100):
        if not any(same(w) for w in workers):break
        time.sleep(.1)
    else:raise RuntimeError('Old scorer exit not confirmed')
    assert all(records(Path(folder))==snap for folder,snap in saved.items())
    assert records(OUT/'matches')==scored
    receipt.update(released=True,released_utc=utc());atomic(path,receipt)
    print(json.dumps(dict(released=[w['pid'] for w in workers],preserved_matrix_games=scored['count'])),flush=True)


def worker():
    import torch
    from scripts import run_pbs_frozen_matrix as queue
    original=queue.prepare_openings
    def guarded(tasks,us,search,policies,log):
        # Resume can skip all finished non-A011 pairs. Load their models/rows
        # before entering A011's precision context, never inside its observer.
        names=sorted({r[key] for r in tasks for key in ('left','right')} - {'A011'})
        for name in names:
            pair=policies[name]
            for seat in (0,1):
                if hasattr(pair[seat],'opening'):
                    pair[seat].opening.plan.p[seat]
        gc.collect();torch.cuda.empty_cache()
        free,total=torch.cuda.mem_get_info()
        reserved=torch.cuda.memory_reserved()
        external=max(0,total-free-reserved)
        log(stage='a011_memory_preflight',free_gib=free/2**30,
            reserved_gib=reserved/2**30,external_gib=external/2**30,
            effective_capacity_gib=(total-external)/2**30)
        if total-external<29*2**30:
            raise RuntimeError('A011 needs an exclusive GPU with >=29 GiB effective capacity; saved progress retained')
        return original(tasks,us,search,policies,log)
    queue.prepare_openings=guarded
    try:queue.run()
    except BaseException:
        queue.event(stage='failed',error=traceback.format_exc());queue.publish();raise


def launch():
    import torch
    from scripts.run_pbs_frozen_matrix import manifest
    manifest()  # Original policy, code and estimator fingerprints stay fixed.
    prior=json.loads((OUT/'worker.json').read_text())
    try:
        current=identity(prior['pid'])
        assert current['state']=='Z','Matrix worker still active'
    except FileNotFoundError:pass
    free,total=torch.cuda.mem_get_info()
    assert free>=29*2**30,f'GPU is not free enough: {free/2**30:.2f} GiB'
    env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/'worker.log').open('a') as f:
        child=subprocess.Popen([sys.executable,'-u','-m','scripts.recover_pbs_frozen_matrix','--worker'],
            cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    atomic(OUT/'worker.json',dict(pid=child.pid,utc=utc()))
    atomic(OUT/'recovery_runtime.json',dict(pid=child.pid,utc=utc(),free_gib=free/2**30,
        allocator='expandable_segments:True',wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        changes=['Release obsolete stopped scorer GPU allocations','Preload candidates before A011 precision context',
                 'Clear unused allocator blocks and check effective GPU capacity before opening solve']))
    print(json.dumps(dict(pid=child.pid,free_gib=free/2**30)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',action='store_true')
    p.add_argument('--launch',action='store_true');p.add_argument('--worker',action='store_true');a=p.parse_args()
    if a.release:release()
    if a.launch:launch()
    if a.worker:worker()
