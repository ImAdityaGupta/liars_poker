"""Approved lossless 5v5 policy migration, with exact checks and queue resume."""
import fcntl,json,shlex,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from scripts.showdown_retention import convert_prefix
from liars_poker.training.prefix_storage import load_prefix
from liars_poker.eval.neural_snapshot_queue import atomic_json,fingerprint
from liars_poker.serialization import load_policy

root=ROOT/'artifacts/showdown_rank6_hybrid34_20261029';run=root/'5v5-hybrid'
torch.set_num_threads(1)
with (root/'owner.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    before=shutil.disk_usage(root).free
    files=sorted((run/'snapshots').glob('*/average_policy/hybrid_prefix.pt'))
    records=[]
    for i,path in enumerate(files):
        policy=path.parent;identity=fingerprint(policy)
        convert_prefix(policy,run/'.policy_components')
        assert fingerprint(policy)==identity
        records.append(dict(policy=str(policy),identity=identity,verified=True))
        result=dict(stage='compressing',done=i+1,total=len(files),free_gib=shutil.disk_usage(root).free/2**30,records=records)
        atomic_json(run/'lossless_compression_20261103.json',result)
        print(json.dumps({k:v for k,v in result.items() if k!='records'}),flush=True)
    # Exercise normal policy loading, in addition to every component equality.
    for path in (files[0],files[-1]):
        policy,_=load_policy(str(path.parent))
        assert hasattr(policy.model_p1,'table_0') and hasattr(policy.model_p2,'table_3')
        del policy
    free=shutil.disk_usage(root).free
    result.update(stage='complete',free_gib=free/2**30,recovered_gib=(free-before)/2**30,all_snapshots_retained=True)
    atomic_json(run/'lossless_compression_20261103.json',result)
    assert free>20*2**30,'Compression complete but not enough headroom to restart'
    rotation=json.loads((root/'rotation.json').read_text())
    rotation.update(stage='paused',error=None)
    atomic_json(root/'rotation.json',rotation)
    assert not (root/'PAUSE').exists(),'Respect an explicit overall pause'
cmd=f'cd {ROOT} && '+shlex.join([sys.executable,'-u','scripts/run_showdown_rotation.py','--root',str(root),'--visit-minutes','60'])+f' >>{root}/rotation.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','showdown_55_after_compression',cmd],check=True)
print(json.dumps(dict(resumed=True,recovered_gib=result['recovered_gib'],free_gib=result['free_gib'])),flush=True)
