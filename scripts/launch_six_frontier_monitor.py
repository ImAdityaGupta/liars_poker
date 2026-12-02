import os,subprocess,sys,json,signal,time,argparse
from scripts.pbs_six_frontier_study import ROOT,OUT,atomic

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--restart',action='store_true');args=parser.parse_args()
    prior=OUT/'monitor.json'
    if prior.exists():
        p=json.loads(prior.read_text())
        try:cmd=open(f"/proc/{p['pid']}/cmdline",'rb').read()
        except OSError:cmd=b''
        if b'scripts.monitor_six_frontier' in cmd:
            if not args.restart:print(json.dumps(p));raise SystemExit(0)
            os.kill(p['pid'],signal.SIGTERM);time.sleep(1)
    with (OUT/'monitor.log').open('ab',buffering=0) as f:
        p=subprocess.Popen([sys.executable,'-m','scripts.monitor_six_frontier'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    row=dict(pid=p.pid,port=18815);atomic(prior,row);print(json.dumps(row))
