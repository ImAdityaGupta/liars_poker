"""Mu dashboard: P1-oriented scores, CIs, training curves and live stages."""
import argparse,gzip,json,shutil,subprocess,time,sys
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_cfr69_r import read
from scripts.monitor_cfr69_rho import HTML as TEMPLATE
from scripts.cfr69_mu_schedule import solve_plan

def state(root):
    status=read(root/'status.json')
    if status.get('status')=='running' and status.get('pid') and not Path('/proc/'+str(status['pid'])).exists():
        status.update(status='disconnected',error='Runner process is absent; saved work is preserved.')
    progress=read(status.get('progress') or root/'missing')
    if 'batches' in progress:progress.update(completed=progress['batches'],total=solve_plan(root,int(status['meta']))['updates'])
    rounds=[]
    for solve in sorted(root.glob('solve_mu*')):
        tag=solve.name.removeprefix('solve_');ev=root/f'evaluation_{tag}';curve=[]
        for folder in sorted((ev/'curve').glob('snapshot_*')):
            m=read(folder/'metrics.json').get('D1')
            if m:curve.append(dict(update=int(folder.name.split('_')[-1]),**m))
        final=read(ev/'metrics.json')
        if 'D1' in final:
            update=int(Path(final['D1']['snapshot']).name.split('_')[-1])
            curve.append(dict(update=update,**final['D1']))
        rounds.append(dict(tag=tag.upper(),final=final,curve=curve,solve=read(solve/'progress.json'),
            optimized=read(ev/'optimized_early_d1/metrics.json').get('optimized_early_D1')))
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):gpu='Unavailable'
    events=[]
    if (root/'events.jsonl').exists():
        for line in (root/'events.jsonl').read_text().splitlines():
            try:events.append(json.loads(line))
            except ValueError:pass
    return dict(status=status,progress=progress,rounds=rounds,gpu=gpu,now=time.time(),free_gib=shutil.disk_usage(root).free/2**30,
        config=read(root/'config.json')|dict(solve_schedule_override=read(root/'solve_schedule.json'),
            active_solve_plan=solve_plan(root,int(status.get('meta',0)))),events=events[-80:],baseline=read(root/'evaluation_s/metrics.json'),
        baseline_early=read(root/'evaluation_s/optimized_early_d1/metrics.json').get('optimized_early_D1'),
        columns={n:read(root/n/'progress.json') for n in ('column_d1_s','column_b','column_j','column_s')})

HTML=TEMPLATE.replace('Rho |','Mu |').replace('RHO SERIES','MU SERIES').replace('rho','mu')
HTML=HTML.replace('Two P2 decisions','Two P1 decisions').replace("P2's first two decisions; use S2 thereafter.","P1's first two decisions; use S1 thereafter.")
HTML=HTML.replace('B, J, S1, exact CALL and D1(S)','B2, J2, full S2, exact CALL and D1(S1)')
HTML=HTML.replace('P2 win','P1 win').replace('p2_win','p1_win')
HTML=HTML.replace("optimize P1's first two decisions with that target fixed", "optimize P2's first reply with that target fixed")
start=HTML.index('<p>The gold line');end=HTML.index('</p>',start)+4
HTML=HTML[:start]+'''<p>Point 0 uses S1's own D1 continuation. Each later point uses that mu policy's own D1.
Error bars are 95% sampling CIs; they exclude continuation-estimation and optimization error.</p>'''+HTML[end:]
HTML=HTML.replace(",{color:colors[2],points:[{x:0,y:.478048},{x:Math.max(1,d.rounds.length),y:.478048}]}",'')
HTML=HTML.replace('B/J and M02+B/M10+B remain fixed controls; they do not silently inherit S.',
                  'B2, J2 and full S2 are fixed controls. D1 is freshly targeted to each evaluated P1 policy.')
HTML=HTML.replace("let keys=['B','J','M02','M10','D1']","let keys=['B','J','S','D1']")
HTML=HTML.replace('B, J and S1 columns against the same frozen S2','B2, J2 and full S2 columns against the same frozen S1')
HTML=HTML.replace('864,501 four-claim','52,394 three-claim').replace(' / 864,501',' / 52,394')
HTML=HTML.replace('2,000 updates per round: 2 × 32,768 deals/update for the first 1,000; 3 × 32,768 for the next 1,000.',
    'Mu01–mu07: 2,000 updates. Mu08 onward: 4,000 updates; 2 × 32,768 deals/player/update for the first 1,000, then 3 × 32,768 for the remaining 3,000.')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--port',type=int,default=18802)
    a=ap.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            api=self.path=='/api/state';payload=json.dumps(state(a.root)).encode() if api else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8')
            if 'gzip' in self.headers.get('Accept-Encoding',''):payload=gzip.compress(payload);self.send_header('Content-Encoding','gzip')
            self.send_header('Cache-Control','no-store');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()

if __name__=='__main__':main()
