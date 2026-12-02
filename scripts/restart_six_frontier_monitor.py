"""Restart only this study's read-only dashboard, validating the old PID."""
import argparse,json,os,signal,socket,subprocess,sys,time
from pathlib import Path

def main(pid):
    root=Path(__file__).resolve().parents[1];out=root/'artifacts/pbs_six_frontier_20261201'
    command=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
    assert command[1:3]==[b'-m',b'scripts.monitor_six_frontier'],command[:3]
    os.kill(pid,signal.SIGTERM)
    until=time.time()+10
    while time.time()<until:
        try:
            with socket.create_connection(('127.0.0.1',18815),timeout=.2):pass
        except OSError:break
        time.sleep(.1)
    else:raise TimeoutError('Old dashboard did not release its port')
    with (out/'monitor.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-m','scripts.monitor_six_frontier'],cwd=root,
            stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    (out/'monitor.pid').write_text(str(p.pid));print(json.dumps(dict(pid=p.pid)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pid',type=int);main(p.parse_args().pid)
