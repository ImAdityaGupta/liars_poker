"""Apply the continuous schedule at a saved round boundary without discarding work."""
import json,subprocess,time
from pathlib import Path

BASE=Path('/root/liars_poker')
OUT=BASE/'artifacts/pbs69_20261105/main'


def alive():
    return subprocess.run(['tmux','has-session','-t','pbs69_main'],capture_output=True).returncode==0


def record(kind,**kw):
    data=dict(kind=kind,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    p=OUT/'midpoint_schedule_update.json';tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(p)
    print(json.dumps(data),flush=True)


def main():
    assert alive(),'Trainer must be running before requesting a boundary pause'
    assert not (OUT/'PAUSE').exists(),'A different pause is already pending'
    (OUT/'PAUSE').write_text('Checkpoint-boundary restart to install continuous training and evaluation, without a deadline.\n')
    queue=json.loads((OUT/'precision_queue.json').read_text())
    queue['kind']='Continuous schedule queued; no deadline'
    queue['note']='At the next saved round boundary, resume without a deadline. Keep B after07:36UTC (1,024 trajectories/seat), then rotate J/best/B with1,280 per seat and roughly20% evaluation compute. At least2 training hours between checks; longer if needed for budget.'
    (OUT/'precision_queue.json').write_text(json.dumps(queue,indent=2))
    record('waiting_for_saved_round')
    limit=time.time()+7200
    while alive():
        if time.time()>limit:raise TimeoutError('Trainer did not reach a checkpoint boundary within2h')
        time.sleep(5)
    status=json.loads((OUT/'status.json').read_text())
    assert status['kind']=='paused',status
    assert (OUT/'checkpoint.pt').is_file()
    record('resuming',saved_round=status['round'])
    subprocess.run(['bash','scripts/resume_pbs69_precision.sh'],cwd=BASE,check=True)
    for _ in range(60):
        time.sleep(2)
        status=json.loads((OUT/'status.json').read_text())
        if status['kind']=='failed':raise RuntimeError(status)
        if alive() and status['kind'] in ('start','collection_start','collection_stage','collection_group'):
            record('resumed',round=status['round'],stage=status['kind']);return
    raise RuntimeError('Resume launched but new training progress was not observed')


if __name__=='__main__':
    try:main()
    except Exception as e:
        record('failed',error=str(e));raise
