"""Restore the prior continuation queue after a successful independent diagnostic."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

REPO=Path('/root/liars_poker');ROOT=REPO/'artifacts/showdown_2v5_meta_20261031'


def start(session,args,log):
    if subprocess.run(['tmux','has-session','-t','='+session],capture_output=True).returncode==0:return
    command='cd '+str(REPO)+' && '+shlex.join([sys.executable,'-u',*args])+' >> '+str(ROOT/log)+' 2>&1'
    subprocess.run(['tmux','new-session','-d','-s',session,command],check=True)


def main():
    summary=json.loads((ROOT/'fixed_target_backward_20261102/p1_03/summary.json').read_text())
    assert summary['games']==1048576
    assert json.loads((ROOT/'rotation.json').read_text())['stage']=='paused'
    (ROOT/'PAUSE_ROTATION').unlink(missing_ok=True);(ROOT/'PAUSE').unlink(missing_ok=True)
    start('showdown_long_solve',['scripts/queue_showdown_long_solve.py','--root',str(ROOT)],'long_solve_queue.log')
    start('showdown_more_meta',['scripts/queue_showdown_more_meta.py','--root',str(ROOT)],'more_meta_queue.log')
    start('showdown_meta_rotation',['scripts/run_showdown_meta_rotation.py','--neural',str(REPO/'artifacts/showdown_rank6_rotation_20261028'),'--meta',str(ROOT),'--minutes','180','--meta-only'],'coordinator.log')
    print('Previous meta queue resumed; diagnostic did not alter production policy or menu.',flush=True)


if __name__=='__main__':main()
