"""Serve dashboards locally, refreshing compressed data over SSH in the background.

Keeps browser requests independent of slow or interrupted remote transfers.
Uses only the standard library and never changes remote training state.
"""
import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlsplit

ENDPOINTS={18804:('179.255.115.6',41237),18805:('175.155.64.241',19239),18806:('38.65.92.36',28800),18807:('ssh3.vast.ai',29368)}
ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port',type=int,choices=ENDPOINTS,required=True)
    args=parser.parse_args()
    host,ssh_port=ENDPOINTS[args.port]
    folder=ROOT/'artifacts/showdown_dashboard_tunnels'/f'cache_{args.port}'
    folder.mkdir(parents=True,exist_ok=True)
    cache={'html':None,'html_updated':0,'views':None,'last_success':None,'error':None}
    ssh=['ssh','-n','-T','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
         '-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',
         '-p',str(ssh_port),'root@'+host]
    if args.port == 18806:
        ssh[1:1] = ['-o', 'UserKnownHostsFile='+str(ROOT/'artifacts/showdown_hybrid45_setup/known_hosts')]

    def fetch(route):
        command=f'curl -fsS --max-time 20 -H Accept-Encoding:gzip http://127.0.0.1:{args.port}{route}'
        result=subprocess.run(ssh+[command],capture_output=True,timeout=70,
                              creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode:raise RuntimeError(f'SSH fetch failed ({result.returncode})')
        return result.stdout

    def refresh():
        while True:
            try:
                if cache['html'] is None or time.time()-cache['html_updated']>60:
                    html=fetch('/')
                    if b'<html' not in html.lower():raise ValueError('Invalid dashboard HTML')
                    cache['html']=html
                    cache['html_updated']=time.time()
                compressed=fetch('/views')
                raw=gzip.decompress(compressed)
                bundle=json.loads(raw)
                if not bundle.get('views') or bundle.get('active') not in bundle['views']:
                    raise ValueError('Invalid dashboard data')
                cache['views']=(raw,compressed)
                cache['last_success']=time.time()
                cache['error']=None
                print(json.dumps(dict(port=args.port,active=bundle['active'],updated=cache['last_success'],bytes=len(compressed))),flush=True)
            except Exception as error:
                cache['error']=str(error)
                print(json.dumps(dict(port=args.port,error=str(error))),flush=True)
            (folder/'status.json').write_text(json.dumps({k:cache[k] for k in ('last_success','error')},indent=2))
            time.sleep(10)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route=urlsplit(self.path).path
            encoding=False
            if route=='/':
                body=cache['html'];content_type='text/html; charset=utf-8'
            elif route=='/views':
                pair=cache['views']
                encoding='gzip' in self.headers.get('Accept-Encoding','')
                body=pair[int(encoding)] if pair else None
                content_type='application/json'
            elif route=='/local-status':
                body=json.dumps({k:cache[k] for k in ('last_success','error')}).encode()
                content_type='application/json'
            else:
                self.send_error(404);return
            if body is None:
                self.send_error(503,'Fetching the first dashboard snapshot; retry shortly');return
            self.send_response(200)
            self.send_header('Content-Type',content_type)
            self.send_header('Content-Length',str(len(body)))
            self.send_header('Cache-Control','no-store')
            if encoding:self.send_header('Content-Encoding','gzip')
            self.end_headers()
            try:self.wfile.write(body)
            except (BrokenPipeError,ConnectionResetError):pass

        def log_message(self,*_):pass

    with ThreadingHTTPServer(('127.0.0.1',args.port),Handler) as server:
        threading.Thread(target=refresh,daemon=True).start()
        server.serve_forever()


if __name__=='__main__':main()
