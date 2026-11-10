"""Durable launch/retry wrapper; a PAUSE marker remains authoritative."""
import sys,time,subprocess,fcntl
from pathlib import Path


def main():
    root=Path('/root/liars_poker');out=root/'artifacts/pbs55_representation_learning_20261110';out.mkdir(exist_ok=True)
    for attempt in range(4):
        with (root/'artifacts/pbs_dual_gpu.lock').open('a') as lock:
            while True:
                if (out/'PAUSE').exists():return
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN);break
                except BlockingIOError:time.sleep(10)
        with (out/'train.log').open('ab') as f:
            r=subprocess.run([sys.executable,'scripts/run_pbs_representation_learning.py'],cwd=root,stdout=f,stderr=f)
        if r.returncode==0:return
        if attempt<3:time.sleep(60)
    raise RuntimeError('Learner failed four times; inspect train.log')


if __name__=='__main__':main()
