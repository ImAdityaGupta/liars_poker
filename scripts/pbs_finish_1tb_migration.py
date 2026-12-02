"""Fail-closed continuation of the authorized migration; never changes the source."""
import hashlib,json,os,shutil,subprocess,time,traceback
from pathlib import Path
from scripts.pbs_transfer_ranges import BASE,REL,WORK,SIZE

RUN=BASE/REL
RUNTIME=BASE/'artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_1tb_20261201'
def emit(stage,**kw):
    data=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    (WORK/'status.json').write_text(json.dumps(data));print(json.dumps(data),flush=True)

def checksum(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def alive(pid):
    p=Path(f'/proc/{pid}/stat')
    return p.exists() and p.read_text().split()[2]!='Z'

def main():
    emit('waiting_for_verified_transfer')
    deadline=time.monotonic()+3*3600
    while True:
        copy=json.loads((WORK/'transfer.json').read_text())
        if (WORK/'ranges_complete.json').exists() and not alive(copy['pid']):break
        if time.monotonic()>deadline:raise TimeoutError('Transfer did not complete; source untouched')
        time.sleep(10)
    assert json.loads((WORK/'ranges_complete.json').read_text())['bytes']==SIZE
    emit('verifying_all_current_inputs')
    inventory=json.loads((WORK/'source_inventory.json').read_text())
    for row in inventory:
        path=RUN/row['path']
        assert path.stat().st_size==row['bytes'] and checksum(path)==row['sha256'],row['path']
    subprocess.run(['/venv/main/bin/python','scripts/pbs_migrate_1tb.py','inspect'],cwd=BASE,check=True)
    (WORK/'source_launch.json').write_bytes((RUN/'launch.json').read_bytes())
    old=json.loads((RUN/'restart/LATEST.json').read_text())
    (WORK/'source_LATEST.json').write_text(json.dumps(old,indent=2))
    # Only latest was migrated. Keep the old backup on source, and remove the
    # unavailable backup reference on destination before rolling publication.
    assert old['generation']=='update_00002580_1796081460544674539'
    old['previous']=None
    (RUN/'restart/LATEST.json').write_text(json.dumps(old))
    source=Path(json.loads((WORK/'source_launch.json').read_text())['cwd'])
    assert not RUNTIME.exists()
    shutil.copytree(source,RUNTIME,symlinks=True)
    patches={}
    for name in ('run_pbs_uniform_six.py','pbs_direct_checkpoint.py','pbs_resource_guard.py'):
        shutil.copy2(BASE/'scripts'/name,RUNTIME/'scripts'/name)
        patches[name]=checksum(RUNTIME/'scripts'/name)
    (WORK/'runtime_patch.json').write_text(json.dumps(dict(base=str(source),runtime=str(RUNTIME),files=patches),indent=2))
    if (RUN/'STOP').exists():(RUN/'STOP').rename(WORK/'source_STOP')
    cmd=json.loads((WORK/'source_launch.json').read_text())['command']
    for flag,value in (('--checkpoint-recovery','replay'),('--average-gib','70')):cmd[cmd.index(flag)+1]=value
    cmd+=['--checkpoint-max-tail','128']
    env=os.environ.copy();env['LD_LIBRARY_PATH']='/usr/lib/x86_64-linux-gnu';env['PYTHONUNBUFFERED']='1'
    def launch(command,phase):
        log=RUN/'worker.log'
        with log.open('ab',buffering=0) as output:
            child=subprocess.Popen(command,cwd=RUNTIME,env=env,stdout=output,stderr=output,stdin=subprocess.DEVNULL,start_new_session=True)
        info=json.loads((WORK/'source_launch.json').read_text())
        info.update(pid=child.pid,command=command,cwd=str(RUNTIME),log=str(log),migration_phase=phase,
                    instance=63415361,source_instance=63261329,average_start=2262)
        (RUN/'launch.json').write_text(json.dumps(info,indent=2))
        emit(phase,pid=child.pid,log=str(log));return child
    child=launch(cmd+['--pause-after-update','2678'],'recovering_96_updates_and_two_new_updates')
    code=child.wait()
    if code:raise RuntimeError(f'Recovery worker exit {code}; source and checkpoint remain retained')
    pointer=json.loads((RUN/'restart/LATEST.json').read_text());generation=RUN/'restart'/pointer['generation']
    meta=json.loads((generation/'manifest.json').read_text())
    assert meta['iteration']==2678 and meta['policy']['average_start']==2262 and meta['policy']['average_updates']==416
    # Independent reader checks the saved policy on both early and deeper rows.
    emit('verifying_saved_playable_policy',update=2678)
    from scripts.pbs_checkpoint_policy import CheckpointOpening
    import torch
    torch.set_num_threads(4)
    opening=CheckpointOpening.load(generation)
    histories=[0,1,3,7,15,31,(1<<3)|(1<<8)|(1<<13)|(1<<18)|(1<<23)]
    for history in histories:
        rows=opening.rows(history)
        assert torch.isfinite(rows).all() and (rows>=0).all()
        torch.testing.assert_close(rows.sum(-1),torch.ones(rows.shape[0]),atol=2e-6,rtol=2e-6)
        if history:assert (rows[:,1:history.bit_length()+1]==0).all()
        else:assert (rows[:,0]==0).all()
    del opening
    (WORK/'recovery_verified.json').write_text(json.dumps(dict(update=2678,source_last_update=2676,
        reconstructed_updates=96,new_updates=2,average_start=2262,average_updates=416,
        numerical_replay_check='passed',policy_rows_checked=len(histories),checkpoint=str(generation)),indent=2))
    launch(cmd,'production_resumed')

if __name__=='__main__':
    try:main()
    except BaseException:
        emit('failed_preserved_source',error=traceback.format_exc());raise
