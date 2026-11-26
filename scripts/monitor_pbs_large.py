"""Compact live dashboard; retains the previous dashboard at /history."""
import argparse
from datetime import datetime,timezone
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from scripts.refit_precision_stats import overlay
from scripts.monitor_pbs_sog_matrix import Handler as PreviousHandler,rows,read,ROOT,LAB

OUT=LAB/'large_opening_20261125'
PAGE=ROOT/'scripts/pbs_large_dashboard.html'
REFIT=LAB/'matrix_refit_20261125'


def refit_payload():
    worker=read(REFIT/'worker.json');process='absent'
    try:
        path=Path(f'/proc/{worker["pid"]}')
        state=(path/'stat').read_text().rsplit(')',1)[1].split()[0]
        command=(path/'cmdline').read_bytes()
        if b'run_pbs_m_refit' in command or b'rescore_pbs_refit_precision' in command:
            process='paused' if state in ('T','t') else 'absent' if state=='Z' else 'running'
    except (OSError,KeyError):pass
    panels=[]
    for arm in ('refit',):
        for folder in sorted((REFIT/arm/'eval_4096').glob('n*')):
            r=read(folder/'result.json')
            if r:panels.append(dict(**overlay(r,read(REFIT/'precision'/arm/'result.json')),arm=arm))
    reference=[]
    for folder in sorted(OUT.glob('eval_*/n*')):
        r=read(folder/'result.json')
        if r:reference.append(overlay(r,read(REFIT/'precision'/f'historical_{r["opening_updates"]}'/'result.json')))
    return dict(utc=datetime.now(timezone.utc).isoformat(),process=process,worker=worker,
        status=read(REFIT/'status.json'),dataset=read(REFIT/'dataset.json'),
        frontier=read(REFIT/'frontier_complete.json') or read(REFIT/'frontier_progress.json'),
        replay_audit=read(REFIT/'historical_replay_audit.json'),
        fit=read(REFIT/'fit_complete.json'),curve=read(REFIT/'fit_curve.json') or [],
        panels=panels,reference=reference,queue=read(REFIT/'queue.json'),
        precision_status=read(REFIT/'precision_status.json'),
        free_gib=shutil.disk_usage(OUT).free/2**30)

def payload():
    worker=read(OUT/'worker.json')
    process='absent'
    try:
        p=Path(f'/proc/{worker["pid"]}')
        if b'run_pbs_large_overnight' in (p/'cmdline').read_bytes():
            state=(p/'stat').read_text().rsplit(')',1)[1].split()[0]
            process='paused' if state in ('T','t') else 'absent' if state=='Z' else 'running'
    except (OSError,KeyError):pass
    panels=[]
    for folder in sorted(OUT.glob('eval_*/n*')):
        r=read(folder/'result.json')
        if not r:continue
        curves=[]
        for s in (0,1):
            mean=m2=0.
            for n,p in enumerate(sorted((folder/'records').glob(f'p{s+1}_*.json')),1):
                value=read(p)['controlled'];delta=value-mean;mean+=delta/n;m2+=delta*(value-mean)
                half=1.96*(max(0,m2)/(n-1)/n)**.5 if n>1 else None
                curves.append(dict(seat=s,n=n,win=100*mean,half=None if half is None else 100*half))
        panels.append(dict(**r,curve=curves))
    reference=[]
    for name in ('c2_uniform4','c4_uniform4_plus1m'):
        folder=LAB/'minraise_d1_20261125'/name
        for prefix in (0,1,2):
            r=read(folder/('ordinary_d1.json' if prefix==0 else f'n{prefix}/result.json'))
            if r:reference.append({**r,'name':name.split('_')[0].upper(),'prefix':prefix})
    return dict(utc=datetime.now(timezone.utc).isoformat(),process=process,worker=worker,
        status=read(OUT/'status.json'),queue=read(OUT/'queue.json'),manifest=read(OUT/'manifest.json'),
        checkpoint=read(OUT/'checkpoint.pt.json'),curves=rows(OUT/'opening_curve.jsonl'),
        panels=panels,reference=reference,free_gib=shutil.disk_usage(OUT).free/2**30,
        saved=[n for n in (4096,8192) if (OUT/f'opening_{n}/complete.json').exists()])

class Handler(PreviousHandler):
    def do_GET(self):
        route=self.path.split('?')[0]
        if route=='/api/refit':
            body=json.dumps(refit_payload(),allow_nan=False).encode();kind='application/json'
        elif route=='/refit' or route=='/' and (REFIT/'manifest.json').exists():
            body=(ROOT/'scripts/pbs_m_refit_dashboard.html').read_bytes();kind='text/html; charset=utf-8'
        elif self.path.startswith('/api/large'):
            body=json.dumps(payload(),allow_nan=False).encode();kind='application/json'
        elif route in ('/','/large'):
            body=PAGE.read_bytes();kind='text/html; charset=utf-8'
        else:
            return super().do_GET()
        try:
            self.send_response(200);self.send_header('Content-Type',kind)
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(body)))
            self.end_headers();self.wfile.write(body)
        except (BrokenPipeError,ConnectionResetError):pass

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=18813)
    p.add_argument('--launch',action='store_true');p.add_argument('--replace-pid',type=int)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        if a.replace_pid:
            cmd=Path(f'/proc/{a.replace_pid}/cmdline').read_bytes()
            assert b'monitor_pbs_sog_matrix.py' in cmd or b'monitor_pbs_large' in cmd
            os.kill(a.replace_pid,signal.SIGTERM)
        with (OUT/'dashboard.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.monitor_pbs_large','--port',str(a.port)],
                cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid,port=a.port)))
    else:ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
