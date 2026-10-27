"""Read-only dashboard for fixed-target, range-sampled two-reply attacks."""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_cfr69_r import read,HTML as STYLE_SOURCE

def build_timing(root,target,progress,now):
    starts=[];end=None;last_start=None
    try:lines=(root/'events.jsonl').read_text().splitlines()
    except OSError:lines=[]
    for line in lines:
        try:event=json.loads(line)
        except ValueError:continue
        if event.get('target')!=target or event.get('stage')!='build':continue
        if event.get('status')=='running' and event.get('started') is not None:
            last_start=float(event['started']);starts.append(last_start);end=None
        elif event.get('status')=='complete' and last_start is not None:
            end=last_start+float(event.get('seconds',0))
    seconds=float(progress.get('seconds',0))
    reused=int(progress.get('reused',0));new=max(0,int(progress.get('completed',0))-reused)
    return dict(wall_seconds=max(0,(end if end is not None else now)-min(starts)) if starts else None,
                session_seconds=seconds,new_roots=new,reused_roots=reused,
                roots_per_minute=60*new/seconds if seconds>0 else None,restarted=len(starts)>1)

def state(root):
    now=time.time()
    s=read(root/'status.json')
    if s.get('status')=='running' and s.get('pid') and not Path('/proc/'+str(s['pid'])).exists():s.update(status='disconnected',error='Runner absent')
    rows=[]
    for target in ('M10','B','S'):
        p=root/target
        progress=read(p/'progress.json')
        rows.append(dict(target=target,progress=progress,timing=build_timing(root,target,progress,now),build=read(p/'build_complete.json'),
                         metrics=read(p/'evaluation/metrics.json'),paired=read(p/'evaluation/paired.json')))
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True,timeout=3).strip()
    except Exception:gpu='Unavailable'
    return dict(status=s,rows=rows,config=read(root/'config.json'),checks=read(root/'checks.json'),
                free_gib=shutil.disk_usage(root).free/2**30,gpu=gpu,now=now,rho_resume=read(root/'rho_resume.json'))

HTML='''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Two-decision P2 attacks</title><style>'''+STYLE_SOURCE.split('<style>')[1].split('</style>')[0]+'''</style>
<main><div class="eyebrow">69 CLAIMS / FIXED-TARGET EVALUATION</div><h1>Optimize P2's first two decisions</h1>
<p>Targets: M10+B, pure B, and complete hybrid S1 at 13,500. All scores are <b>P1 win rates</b>;
lower means a stronger attack. Every target has its own full frozen D1 continuation.</p>
<div class="grid"><div class="card"><div class="muted">Run</div><div class="big" id="run"></div><div id="stage"></div></div>
<div class="card"><div class="muted">Public roots completed</div><div class="big" id="progress"></div><div class="bar"><div class="fill" id="fill"></div></div><p id="elapsed"></p><p id="rate"></p><small id="session"></small></div>
<div class="card"><div class="muted">GPU / free disk</div><div id="gpu"></div><p id="disk"></p></div></div><p class="error" id="error"></p>
<section><h2>Fresh whole-game scores</h2><p>65,536 paired deals per attacker. D1 throughout; optimized first then D1;
optimized first and second then D1. Confidence intervals cover evaluation sampling, not optimization error.</p><div id="scores" class="scroll"></div></section>
<section><h2>Paired changes in P1 wins</h2><p>Negative changes mean the new attacker wins more.</p><div id="paired" class="scroll"></div></section>
<section><h2>How often games continue</h2><div id="reach" class="scroll"></div></section>
<section><h2>Construction</h2><p>52,394 public three-claim histories per target. At each P2 hand, sample 64 P1 hands from
the target-induced range and test every legal second action. CALL and a final-claim raise are exact.
Other actions share sampled hands/random numbers. Solve the first response by backward induction.
Completed roots are saved and reused after interruption.</p>
<p>Rho is paused during this queue and resumes afterward. Mu continues on the other VM.
Elapsed build time includes pauses and restarts. Throughput counts newly completed public roots in the current build session;
it is an average, not an instantaneous speed or a count of evaluation games. Later roots can be much cheaper.</p><pre id="details"></pre></section>
<small id="updated"></small></main><script>
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(4)+'%';
const table=(heads,rows)=>'<table><tr>'+heads.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>';
const metric=x=>x?pct(x.p1_win)+'<br><small>['+x.p1_win_ci95.map(pct).join(', ')+'] · n='+x.games.toLocaleString()+'</small>':'Pending';
const est=x=>x?pct(x.mean)+' ['+x.ci95.map(pct).join(', ')+']':'Pending';
function render(d){const s=d.status,row=d.rows.find(r=>r.target===s.target)||{},p=row.progress||{},t=row.timing||{};
$('run').textContent=s.status||'Preparing';$('stage').textContent=(s.target||'')+' '+(s.stage||'');
$('progress').textContent=(p.completed||0).toLocaleString()+' / '+(p.total||52394).toLocaleString();
$('fill').style.width=(100*(p.completed||0)/(p.total||52394))+'%';
$('elapsed').textContent=t.wall_seconds!=null?'Total '+(s.target||'')+' build elapsed: '+(t.wall_seconds/60).toFixed(1)+' min (including pauses/restarts)':'Build not started';
$('rate').textContent=t.roots_per_minute!=null?t.roots_per_minute.toFixed(1)+' roots/min — average '+(t.restarted?'since restart':'this build session'):'';
$('session').textContent=t.session_seconds?('Current session: '+(t.session_seconds/60).toFixed(1)+' min; '+(t.new_roots||0).toLocaleString()+' new roots; '+(t.reused_roots||0).toLocaleString()+' previously saved roots reused.'):'';
$('gpu').textContent=d.gpu;$('disk').textContent=d.free_gib.toFixed(1)+' GiB free';$('error').textContent=s.error||'';
$('scores').innerHTML=table(['P1 target','D1','One optimized decision','Two optimized decisions'],d.rows.map(r=>[r.target,...['D1','one','two'].map(k=>metric(r.metrics[k]))]));
$('paired').innerHTML=table(['P1 target','One minus D1','Two minus D1','Two minus one'],d.rows.map(r=>[r.target,...['one_minus_D1','two_minus_D1','two_minus_one'].map(k=>est(r.paired[k]))]));
$('reach').innerHTML=table(['Target','Attacker','Reaches P2 second decision','Reaches P1 third decision'],d.rows.flatMap(r=>['D1','one','two'].map(k=>[r.target,k,est(r.metrics[k]?.reach_p2_second),est(r.metrics[k]?.reach_p1_third)])));
$('details').textContent=JSON.stringify({config:d.config,checks:d.checks,status:s,progress:p,rho_resume:d.rho_resume},null,2);
$('updated').textContent='Updated '+new Date().toLocaleTimeString();}
async function refresh(){try{const r=await fetch('/api/state');if(!r.ok)throw Error(r.status);render(await r.json())}catch(e){$('error').textContent=String(e)}finally{setTimeout(refresh,10000)}}refresh();
</script>'''

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--port',type=int,default=18803);a=ap.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            api=self.path=='/api/state';data=json.dumps(state(a.root)).encode() if api else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
