"""Launch the validated meta/4v4 rotation; never delete experiment artifacts."""
import fcntl,json,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.showdown_four_meta_core import read_json,write_json


def main():
    meta=ROOT/'artifacts/showdown_2v5_meta_20261031'
    neural=ROOT/'artifacts/showdown_rank6_rotation_20261028'
    assert read_json(meta/'benchmark.json').get('passed')
    assert read_json(neural/'rotation.json').get('stage')=='paused'
    assert (neural/'PAUSE').exists()
    config=dict(cutoff=4,replicas=8,root_batch=1024,d1_root_batch=1024,
                column_block_size=1024,trajectory_batch=4194304,
                oracle_public_batch=4096,oracle_child_batch=4096,
                updates=2000,deals=32768,microbatch=32768,parent_batch=524288,
                diagnostic_updates=1000,snapshot_every=500,eval_games=65536,
                seed=20261031,max_meta=4,max_column_ram_gib=48,seat_order=[1,0])
    # Final sweep may improve the last setting; select by cold-cache measured
    # throughput across both D1 seats, not the quickest single cherry-picked row.
    tuning=read_json(meta/'final_tuning.json')
    if not isinstance(tuning,list) or len(tuning)<8:raise RuntimeError('Final sweep incomplete')
    candidates={}
    for row in tuning:
        if row.get('oom'):continue
        key=(row['root_batch'],row['trajectory_batch'],row['public_batch'],row['child_batch'])
        candidates.setdefault(key,[]).append(row)
    eligible={k:v for k,v in candidates.items() if len(v)==2}
    best=min(eligible,key=lambda k:sum(r['projected_active_hours'] for r in eligible[k]))
    config.update(root_batch=best[0],d1_root_batch=best[0],trajectory_batch=best[1],
                  oracle_public_batch=best[2],oracle_child_batch=best[3])
    # A block must actually be large enough to realize the tuned public batch.
    config['column_block_size']=best[0]
    with (neural/'owner.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for session in ('showdown_meta_rotation','showdown_r6_rotation'):
            assert subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode!=0,session
        if (meta/'config.json').exists():assert read_json(meta/'config.json')==config
        else:write_json(meta/'config.json',config)
        # Baseline direct-D1 reference remains the original high-sample score;
        # fresh candidate and optimized-start scores receive separate records.
        write_json(meta/'rotation.json',dict(stage='launching',next='meta',updated_unix=time.time()))
    for session,command in [
        ('showdown_meta_monitor',f'{sys.executable} -u scripts/monitor_showdown_four_meta.py --root {meta} --port 18807 >> {meta}/monitor.log 2>&1'),
        ('showdown_meta_rotation',f'{sys.executable} -u scripts/run_showdown_meta_rotation.py --neural {neural} --meta {meta} --minutes 60 >> {meta}/outer.log 2>&1')]:
        subprocess.run(['tmux','new-session','-d','-s',session,command],cwd=ROOT,check=True)
    print(json.dumps(config,indent=2))


if __name__=='__main__':main()
