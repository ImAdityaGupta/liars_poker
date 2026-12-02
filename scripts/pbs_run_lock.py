"""Prevent two workers from mutating the same committed training trace."""
from contextlib import contextmanager
from pathlib import Path
import os


class RunBusy(RuntimeError):pass


@contextmanager
def exclusive_run(folder):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'run.lock').open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            if os.fstat(lock.fileno()).st_size==0:lock.write(b' ');lock.flush()
            lock.seek(0)
            try:msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as error:raise RunBusy(f'Run already active: {folder}') from error
        else:
            import fcntl
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as error:raise RunBusy(f'Run already active: {folder}') from error
        try:yield
        finally:
            if os.name=='nt':lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(lock,fcntl.LOCK_UN)
