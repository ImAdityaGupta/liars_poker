"""After verified migration, refresh waiting services and resume existing meta work."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

REPO=Path('/root/liars_poker')
ROOT=REPO/'artifacts/showdown_2v5_meta_20261031'


def read(name):return json.loads((ROOT/name).read_text())


def start(session,args,log):
    command='cd '+str(REPO)+' && '+shlex.join([sys.executable,'-u',*args])+' >> '+shlex.quote(str(ROOT/log))+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,command],check=True)


def main():
    report=read('storage_migration_20261102.json')
    assert report['stage']=='complete' and report.get('verification')
    assert read('rotation.json')['stage']=='resource_limit'
    assert read('long_solve_queue.json')['stage']=='waiting_for_meta_completion'
    assert read('more_meta_queue.json')['stage']=='waiting_for_long_solve'
    # Reload waiting orchestrators so extension pins and storage changes apply.
    for session in ('showdown_long_solve','showdown_more_meta','showdown_meta_monitor'):
        subprocess.run(['tmux','kill-session','-t','='+session],check=True)
    start('showdown_long_solve',['scripts/queue_showdown_long_solve.py','--root',str(ROOT)],'long_solve_queue.log')
    start('showdown_more_meta',['scripts/queue_showdown_more_meta.py','--root',str(ROOT)],'more_meta_queue.log')
    start('showdown_meta_monitor',['scripts/monitor_showdown_four_meta.py','--root',str(ROOT),'--port','18807'],'monitor.log')
    start('showdown_meta_rotation',['scripts/run_showdown_meta_rotation.py','--neural',str(REPO/'artifacts/showdown_rank6_rotation_20261028'),'--meta',str(ROOT),'--minutes','180','--meta-only'],'coordinator.log')
    print('Resumed existing meta sequence; 4v4 remains parked.',flush=True)


if __name__=='__main__':main()
