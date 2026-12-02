"""Detach the monitor and a disconnect-recovery watcher; never duplicate a worker."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic


def running(module):
    found=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            words=p.read_bytes().split(b'\0')
            if module.encode() in words and (p.parent/'stat').read_text().split()[2]!='Z':found.append(int(p.parent.name))
        except OSError:pass
    return found


def start(module,log,extra=()):
    with (OUT/log).open('ab',buffering=0) as f:
        child=subprocess.Popen([sys.executable,'-u','-m',module,*extra],cwd=ROOT,env=os.environ,
            stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    return child.pid


def watch():
    while True:
        if (OUT/'complete.json').exists() or (OUT/'failed.json').exists():return
        workers=running('scripts.queue_six_closeout')
        children=running('scripts.exact_six_frontier')+running('scripts.check_six_closeout')
        request=OUT/'restart_when_waiting'
        if request.exists() and workers and not children:
            queue=json.loads((OUT/'queue.json').read_text())
            if queue['stage']=='waiting_for_opponent_upload':
                # Safe boundary: no scoring process, all completed records saved.
                for pid in workers:os.kill(pid,signal.SIGTERM)
                request.rename(OUT/'restart_when_waiting_applied')
                time.sleep(2)
                continue
        if not workers and not children:
            pid=start('scripts.queue_six_closeout','detached_queue.log')
            atomic(OUT/'watcher_restart.json',dict(pid=pid,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        time.sleep(30)


def main():
    if '--watch' in sys.argv:watch();return
    monitor=running('scripts.monitor_six_closeout')
    if not monitor:monitor=[start('scripts.monitor_six_closeout','dashboard.log')]
    # This launcher is the only process with this module before spawning watcher.
    others=[p for p in running('scripts.launch_six_closeout_aux') if p!=os.getpid()]
    if '--replace-watcher' in sys.argv:
        for pid in others:
            words=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            assert b'--watch' in words
            os.kill(pid,signal.SIGTERM)
        time.sleep(.5)
        others=[]
    watcher=others or [start('scripts.launch_six_closeout_aux','watcher.log',('--watch',))]
    result=dict(monitor=monitor,watcher=watcher,worker=running('scripts.queue_six_closeout'))
    atomic(OUT/'aux_processes.json',result);print(json.dumps(result))


if __name__=='__main__':main()
