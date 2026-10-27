"""Read-only 18e dashboard with exact exploitability and explicit time units."""
import argparse,json,shutil,subprocess,sys,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.monitor_cfr_plus_18_root_o4_followup import last_row

def read(p):
    try:return json.loads(p.read_text())
    except (OSError,ValueError):return {}

def state(root):
    run=root/'ramp8m';s=read(root/'supervisor.json');train=last_row(run/'training.jsonl')
    if s.get('status')=='running' and not Path('/proc/'+str(s.get('pid'))).exists():s.update(status='disconnected')
    pending=list((run/'policy_snapshots').glob('*/FIT_INPUT.pt'))
    rows=[]
    try:
        for line in (run/'evaluations.jsonl').read_text().splitlines():
            try:rows.append(json.loads(line))
            except ValueError:pass
    except OSError:pass
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader'],text=True,timeout=3).strip()
    except Exception:gpu='Unavailable'
    return dict(supervisor=s,training=train,evaluations=rows,manifest=read(run/'manifest.json'),
        pending_fits=len(pending),gpu=gpu,free_gib=shutil.disk_usage(root).free/2**30,now=time.time(),
        stage='O4 fit / snapshot' if pending else 'Tabular training',
        last_training_age=time.time()-(run/'training.jsonl').stat().st_mtime if train else None)

PAGE='''<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>18e · ramp8m</title><style>
body{font:15px system-ui;background:#0e1726;color:#e5edf7;margin:0 auto;padding:32px;max-width:1450px}h1{font-size:36px;margin:8px 0}h2{font-size:20px}small,.muted{color:#a7b7cc}.eyebrow{color:#70ded0;letter-spacing:2px;font-size:12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px;margin:24px 0}.card,section{background:#192539;border:1px solid #2d3c53;border-radius:14px;padding:20px;margin-bottom:18px}.big{font-size:29px;font-weight:650;margin:8px 0}.error{color:#ff9e91}svg{width:100%;height:auto}button,select{background:#243751;color:#fff;border:1px solid #52647d;border-radius:6px;padding:7px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:right;padding:9px;border-bottom:1px solid #304057}th:first-child,td:first-child{text-align:left}.scroll{overflow:auto}pre{white-space:pre-wrap;font-size:12px}a{color:#70ded0}</style>
<div class="eyebrow">18 CLAIMS + EXACT · TABULAR REGRETS / NEURAL AVERAGE</div><h1>18e · ramp8m</h1>
<p class="muted">From scratch, seed 17. Increasing traversals, 8M strategy records per player, GPU O4 refits. Both seats evaluated by full exact best response.</p>
<div class="grid"><div class="card"><small>Run state</small><div id="status" class="big">Loading</div><div id="stage"></div></div>
<div class="card"><small>Latest training update</small><div id="iteration" class="big">—</div><div id="roots"></div></div>
<div class="card"><small>Latest O4 exact exploitability</small><div id="latest" class="big">Pending</div><div id="best"></div></div>
<div class="card"><small>Elapsed minutes</small><div id="time" class="big">—</div><div id="wall"></div></div></div>
<p id="error" class="error"></p>
<section><h2>Exact exploitability</h2><label>Horizontal axis <select id="axis" onchange="draw()"><option value="iteration">Iterations</option><option value="measured_training_min">Training minutes</option><option value="roots">Cumulative roots per player</option></select></label>
<label><input id="logx" type="checkbox" checked onchange="draw()"> Log horizontal axis</label>
<p class="muted">Logarithmic exploitability. <span style="color:#70ded0">● O4 average</span> · <span style="color:#ffbd70">● Online average</span>. Exact tree evaluation has no Monte Carlo confidence interval. Lower is better.</p><div id="plot"></div></section>
<section><h2>Latest exact evaluations</h2><p class="muted">Exploitability = BR(P1) win + BR(P2) win − 1. BR(P1) attacks our P2 strategy; BR(P2) attacks our P1 strategy. The 18e game value is not assumed to be 50% or the ordinary game's value.</p><div id="scores" class="scroll"></div></section>
<section><h2>Work and settings</h2><p id="hardware"></p><p>20-hour measured-training budget. Roots per player rise from 512 to 32,768 by 600 training minutes, then to 65,536 by 1,200. CPU tabular updates; GPU used for O4 fitting. Training minutes exclude checkpointing, O4 fitting and evaluation.</p><p>First snapshot at 1 training minute, then 15, 30, … minutes. O4 uses 5,000 fitting steps per player. Checkpoint and playable snapshots are saved. This dashboard remains available when training finishes.</p><details><summary>Run details</summary><pre id="details"></pre></details></section><small id="updated"></small>
<script>
const $=id=>document.getElementById(id);let data=null;const fmt=(x,d=6)=>x==null?'—':Number(x).toFixed(d),esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;');
function draw(){if(!data)return;const axis=$('axis').value,lx=$('logx').checked,rows=data.evaluations.filter(r=>r.exploitability>0);
const x=r=>axis==='roots'?r.cumulative_roots_per_player:r[axis];const groups=['o4','online'].map(k=>rows.filter(r=>r.policy_kind===k&&x(r)>0).sort((a,b)=>x(a)-x(b)));
const all=groups.flat();if(!all.length){$('plot').innerHTML='<p class="muted">Waiting for the first exact evaluation. Training, O4 fitting and evaluation are separate stages.</p>';return;}
const xx=r=>lx?Math.log10(x(r)):x(r),yy=r=>Math.log10(r.exploitability);let xmin=Math.min(...all.map(xx)),xmax=Math.max(...all.map(xx)),ymin=Math.floor(Math.min(...all.map(yy))),ymax=Math.ceil(Math.max(...all.map(yy)));
if(xmin===xmax){xmin-=lx?.1:Math.max(1,Math.abs(xmin)*.05);xmax+=lx?.1:Math.max(1,Math.abs(xmax)*.05);}if(ymin===ymax)ymax++;
const px=v=>80+940*(v-xmin)/(xmax-xmin),py=v=>320-270*(v-ymin)/(ymax-ymin);let svg='<svg viewBox="0 0 1060 375" role="img" aria-label="Exact exploitability over training">';
for(let y=ymin;y<=ymax;y++){let v=py(y);svg+=`<line x1="80" x2="1020" y1="${v}" y2="${v}" stroke="#34465f"/><text x="70" y="${v+5}" text-anchor="end" fill="#b8c7db">${Number(10**y).toPrecision(1)}</text>`;}
for(let i=0;i<=5;i++){let v=xmin+(xmax-xmin)*i/5,label=lx?10**v:v;svg+=`<text x="${px(v)}" y="347" text-anchor="middle" fill="#b8c7db">${label>=1e6?(label/1e6).toFixed(1)+'M':Math.round(label).toLocaleString()}</text>`;}
groups.forEach((g,i)=>{let c=['#70ded0','#ffbd70'][i];svg+=`<polyline fill="none" stroke="${c}" stroke-width="2.5" points="${g.map(r=>px(xx(r))+','+py(yy(r))).join(' ')}"/>`;g.forEach(r=>svg+=`<circle cx="${px(xx(r))}" cy="${py(yy(r))}" r="4" fill="${c}"><title>${r.policy_kind}: iteration ${r.iteration}, exact exploitability ${r.exploitability}</title></circle>`);});$('plot').innerHTML=svg+'</svg>';}
function render(s){data=s;const t=s.training,p=s.supervisor,o=s.evaluations.filter(r=>r.policy_kind==='o4').sort((a,b)=>a.iteration-b.iteration),last=o.at(-1);
$('status').textContent=p.status||'Starting';$('stage').textContent=s.stage;$('error').textContent=p.error||'';
$('iteration').textContent=t.iteration!=null?'Iteration '+t.iteration.toLocaleString():'Starting';$('roots').textContent=t.roots_per_player!=null?t.roots_per_player.toLocaleString()+' roots/player/update · '+((t.cumulative_roots_per_player||0)/1e6).toFixed(2)+'M total/player':'';
$('latest').textContent=last?fmt(last.exploitability):'Pending';$('best').textContent=o.length?'Best: '+fmt(Math.min(...o.map(r=>r.exploitability)))+' · latest at iteration '+last.iteration:'Full exact evaluation queued after first snapshot';
$('time').textContent=fmt(t.measured_training_min,1)+' training min';$('wall').textContent=p.started?'Wall time: '+fmt(((p.finished||s.now)-p.started)/60,1)+' min (includes other stages)':'';
$('hardware').textContent='GPU: '+s.gpu+' · Disk free: '+fmt(s.free_gib,1)+' GiB · Pending fits: '+s.pending_fits+' · Last training update: '+fmt(s.last_training_age/60,1)+' min ago';
$('scores').innerHTML='<table><tr><th>Policy</th><th>Iteration</th><th>Training min</th><th>Exact exploitability</th><th>BR(P1) win</th><th>BR(P2) win</th><th>Eval seconds</th></tr>'+[...s.evaluations].sort((a,b)=>b.iteration-a.iteration).slice(0,30).map(r=>`<tr><td>${esc(r.policy_kind)}</td><td>${r.iteration}</td><td>${fmt(r.measured_training_min,1)}</td><td>${fmt(r.exploitability)}</td><td>${fmt(r.p_first*100,4)}%</td><td>${fmt(r.p_second*100,4)}%</td><td>${fmt(r.evaluation_s,1)}</td></tr>`).join('')+'</table>';
$('details').textContent=JSON.stringify({supervisor:p,manifest:s.manifest},null,2);$('updated').textContent='Updated '+new Date().toLocaleTimeString();draw();}
async function refresh(){try{const r=await fetch('/api/state');if(!r.ok)throw Error(r.status);render(await r.json());}catch(e){$('error').textContent=String(e);}finally{setTimeout(refresh,15000);}}refresh();
</script></html>'''

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--port',type=int,default=18804);a=ap.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            api=self.path=='/api/state';payload=json.dumps(state(a.root)).encode() if api else PAGE.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
