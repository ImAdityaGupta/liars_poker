"""Apply evaluator fixes after the current learner saves its round."""
import sys,time,subprocess,fcntl,argparse
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--arm',choices=['A','B'],default='B');a=p.parse_args()
root=Path('/root/liars_poker');out=root/f'artifacts/pbs55_seat_{a.arm}_20261110'
pause=out/'PAUSE';pause.write_text('Apply validated evaluator boundary fix after this round.\n')
with (out.parent/'pbs_dual_gpu.lock').open('a') as lock:
    while True:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
        except BlockingIOError:time.sleep(10)
    pause.unlink()
subprocess.run([sys.executable,'scripts/launch_pbs_seat_vm.py','--arm',a.arm],cwd=root,check=True)
