"""Read-only R-series dashboard; no external JavaScript dependencies."""
import argparse
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def read(path):
    try:return json.loads(Path(path).read_text())
    except (OSError,ValueError):return {}


def state(root):
    status=read(root/'status.json');pid=status.get('pid')
    if status.get('status')=='running' and pid and not Path(f'/proc/{pid}').exists():
        status['status']='disconnected';status['error']='Runner process is absent; saved progress is preserved.'
    progress=read(status.get('progress') or root/'missing')
    rounds=[]
    for solve in sorted(root.glob('solve_r*')):
        tag=solve.name.removeprefix('solve_');ev=root/f'evaluation_{tag}'
        trace=[]
        try:
            for line in (solve/'updates.jsonl').read_text().splitlines():
                try:trace.append(json.loads(line))
                except ValueError:pass
        except OSError:pass
        curve=[]
        for folder in sorted((ev/'curve').glob('snapshot_*')):
            m=read(folder/'metrics.json').get('D1')
            if m:curve.append(dict(update=int(folder.name.split('_')[-1]),**m))
        final=read(ev/'metrics.json')
        if 'D1' in final:curve.append(dict(update=read(solve/'complete.json').get('iteration',2000),**final['D1']))
        rounds.append(dict(tag=tag.upper(),solve=read(solve/'progress.json'),config=read(solve/'config.json'),
                           final=final,optimized=read(ev/'optimized_early_d1/metrics.json').get('optimized_early_D1'),
                           optimization=read(ev/'optimized_early_d1/optimization.json'),curve=curve,
                           trace=trace[-100:],column=read(root/f'column_d1_{tag}/progress.json'),
                           column_metrics=read(root/f'column_d1_{tag}/metrics.json')))
    gpu='Unavailable'
    try:gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,memory.total','--format=csv,noheader'],text=True,timeout=3).strip()
    except (OSError,subprocess.SubprocessError):pass
    events=[]
    try:events=[json.loads(x) for x in (root/'events.jsonl').read_text().splitlines() if x.strip()]
    except (OSError,ValueError):pass
    return dict(status=status,progress=progress,rounds=rounds,gpu=gpu,now=time.time(),baseline=read(root/'evaluation_b/metrics.json'),
                baseline_early=read(root/'evaluation_b/optimized_early_b_call/replay/metrics.json').get('optimized_early_B_CALL'),
                baseline_early_progress=read(root/'evaluation_b/optimized_early_b_call/progress.json'),
                baseline_early_replay=read(root/'evaluation_b/optimized_early_b_call/replay/progress.json'),
                free_gib=shutil.disk_usage(root).free/2**30,config=read(root/'config.json'),events=events[-60:])


HTML=r'''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R · two P2 decisions</title><style>
:root{color-scheme:dark}body{margin:0;background:#0c1421;color:#e8effb;font:15px system-ui}main{max-width:1450px;margin:auto;padding:32px}h1{font-size:34px;margin:8px 0}h2{font-size:20px}p{color:#a9bad0;line-height:1.6}.eyebrow{color:#60ddba;letter-spacing:3px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:16px}.card,section{background:#142135;border:1px solid #26364d;border-radius:14px;padding:20px;margin:18px 0}.card{margin:0}.big{font-size:27px;font-weight:650;margin:8px 0}.muted{color:#9cb0ca}.bar{height:8px;background:#26364d;border-radius:5px;overflow:hidden}.fill{height:100%;background:#60ddba;width:0}canvas{width:100%;height:310px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:12px 10px;text-align:left;border-bottom:1px solid #29394e}small{color:#a4b7cf}.scroll{overflow:auto}.error{color:#ff9999}details{margin:14px 0}pre{white-space:pre-wrap;max-height:300px;overflow:auto}select{padding:8px;background:#22344d;border:0;color:white;border-radius:8px}.legend span{margin-right:22px}.steps{color:#b4c4d8;line-height:1.9}</style>
<main><div class="eyebrow">69 CLAIMS / R SERIES</div><h1>Learning both P2 decisions</h1><p>B + CALL initially · add one frozen D1 responder per round · B after P2’s second decision. All scores below are <b>P2 win rates</b>; higher is better.</p>
<div class="grid"><div class="card"><div class="muted">Run state</div><div class="big" id="run">Connecting…</div><div id="stage"></div></div><div class="card"><div class="muted">Current stage progress</div><div class="big" id="progress">—</div><div class="bar"><div class="fill" id="fill"></div></div><p id="rate"></p></div><div class="card"><div class="muted">Stage elapsed / GPU</div><div class="big" id="elapsed">—</div><div id="gpu"></div></div><div class="card"><div class="muted">Free disk / menu</div><div class="big" id="disk">—</div><div id="menu"></div></div></div><p id="error" class="error"></p>
<section><h2>Main diagnostic: optimized early play + own frozen D1(R)</h2><p>Appears after that R policy’s continuation column finishes. P1’s two early decisions are optimized with R held fixed, then tested on independent rollouts. Error bars show 95% sampling CIs; they do not include continuation-table or optimization error.</p><p><span style="color:#69adff">Blue point at 0: Pure B versus optimized early + B/CALL.</span> Green points: R versus optimized early + own D1. These use different continuation menus.</p><p id="baselineEarly"></p><canvas id="main"></canvas></section>
<section><h2>Whole-game scores by meta iteration</h2><div class="legend" id="legend"></div><canvas id="fixed"></canvas><div class="scroll"><table id="scores"></table></div></section>
<section><h2>CFR+ checkpoints <select id="round"></select></h2><p>Own fresh D1 at each saved checkpoint. Intermediate: 4,096 games; final: 16,384. These supporting checks run after the training stage, before building the next column.</p><canvas id="curve"></canvas><div id="curveNumbers" class="scroll"></div></section>
<section><h2>What happens next</h2><div class="steps">1. Build B’s four-claim values once (864,501 histories; 16 rollouts per compatible hand pair).<br>2. Train R with 2,000 CFR+ updates: 2 × 32,768 deals/update, then 3 × 32,768.<br>3. Evaluate against B, J, M02, M10 and own fresh D1; score CFR+ checkpoints.<br>4. Build D1(R)’s full continuation column using 8 workers and a shared task queue.<br>5. Optimize P1’s early play and evaluate 65,536 fresh games.<br>6. Add D1(R) to the menu and repeat.</div><p>Training uses Monte Carlo continuation estimates. No score here is exact exploitability. A missing main-diagnostic point means its continuation column or replay has not finished.</p></section>
<section><h2>Stage history</h2><div class="scroll"><table id="events"></table></div><details><summary>Live details and settings</summary><pre id="details"></pre></details></section><small id="updated"></small></main>
<script>
const $=id=>document.getElementById(id),colors=['#60ddba','#69adff','#e7bc69','#d298ed','#ff8996'];let data;
const pct=x=>(100*x).toFixed(3)+'%',duration=s=>s>=3600?(s/3600).toFixed(2)+' h':(s/60).toFixed(1)+' min';
const value=m=>m?pct(m.p2_win)+'<br><small>['+m.p2_win_ci95.map(pct).join(', ')+'] · n='+m.games.toLocaleString()+'</small>':'—';
function chart(id,series){const canvas=$(id),dpr=window.devicePixelRatio||1,w=canvas.clientWidth,h=310;canvas.width=w*dpr;canvas.height=h*dpr;const c=canvas.getContext('2d');c.scale(dpr,dpr);c.clearRect(0,0,w,h);let pts=series.flatMap(s=>s.points);if(!pts.length){c.fillStyle='#a9bad0';c.fillText('Waiting for completed evaluations',55,145);return}let xs=pts.map(p=>p.x),ys=pts.flatMap(p=>p.ci||[p.y]);let xmin=Math.min(...xs),xmax=Math.max(...xs),lo=Math.max(0,Math.min(...ys)-.005),hi=Math.min(1,Math.max(...ys)+.005);if(xmin===xmax){xmin-=.5;xmax+=.5}const X=x=>58+(x-xmin)/(xmax-xmin)*(w-85),Y=y=>h-38-(y-lo)/(hi-lo)*(h-65);c.font='12px system-ui';for(let i=0;i<=5;i++){let y=lo+(hi-lo)*i/5;c.strokeStyle='#29394e';c.beginPath();c.moveTo(55,Y(y));c.lineTo(w-22,Y(y));c.stroke();c.fillStyle='#afc1d8';c.fillText((y*100).toFixed(1)+'%',5,Y(y)+4)}for(let x of [...new Set(xs)]){c.fillStyle='#afc1d8';c.fillText(String(x),X(x)-9,h-12)}for(let s of series){c.strokeStyle=s.color;c.fillStyle=s.color;c.lineWidth=2;c.beginPath();s.points.forEach((p,i)=>i?c.lineTo(X(p.x),Y(p.y)):c.moveTo(X(p.x),Y(p.y)));c.stroke();for(let p of s.points){if(p.ci){c.beginPath();c.moveTo(X(p.x),Y(p.ci[0]));c.lineTo(X(p.x),Y(p.ci[1]));c.stroke()}c.beginPath();c.arc(X(p.x),Y(p.y),4,0,7);c.fill()}}}
function curve(){if(!data)return;let r=data.rounds.find(r=>r.tag===$('round').value);let points=(r?.curve||[]).map(p=>({x:p.update,y:p.p2_win,ci:p.p2_win_ci95}));chart('curve',[{color:colors[0],points}]);$('curveNumbers').innerHTML='<table><tr><th>CFR+ update</th><th>P2 vs own D1 · 95% CI</th></tr>'+(r?.curve||[]).map(p=>'<tr><td>'+p.update+'</td><td>'+value(p)+'</td></tr>').join('')+'</table>'}
function render(d){data=d;let s=d.status,p=d.progress;let done=p.completed??p.games??0,total=p.total??1;$('run').textContent=s.status||'Starting';$('stage').textContent=(s.meta?'R'+String(s.meta).padStart(2,'0')+' · ':'')+(s.stage||'Preparing');$('progress').textContent=done.toLocaleString()+' / '+total.toLocaleString();$('fill').style.width=Math.min(100,100*done/total)+'%';let elapsed=Math.max(0,d.now-(s.started||d.now));$('elapsed').textContent=duration(elapsed);$('gpu').textContent=d.gpu;$('disk').textContent=d.free_gib.toFixed(1)+' GiB';$('menu').textContent=(Math.max(1,s.meta||1)+1)+' options in current solve';$('rate').textContent=p.seconds&&done?((done-(p.reused_roots||0))/p.seconds).toFixed(1)+' items/s · '+(p.opponent||p.status||''):p.status||'';$('error').textContent=s.error||'';
$('baselineEarly').innerHTML=d.baseline_early?'Pure B / optimized early + B/CALL: '+value(d.baseline_early):'B/CALL reference: '+(d.baseline_early_progress?.status||'pending')+' '+(d.baseline_early_progress?.completed||0).toLocaleString()+' / 864,501 histories';chart('main',[{color:colors[1],points:d.baseline_early?[{x:0,y:d.baseline_early.p2_win,ci:d.baseline_early.p2_win_ci95}]:[]},{color:colors[0],points:d.rounds.filter(r=>r.optimized).map(r=>({x:Number(r.tag.slice(1)),y:r.optimized.p2_win,ci:r.optimized.p2_win_ci95}))}]);let keys=['B','J','M02','M10','D1'];$('legend').innerHTML=keys.map((k,i)=>'<span style="color:'+colors[i]+'">● '+k+'</span>').join('');chart('fixed',keys.map((k,i)=>({color:colors[i],points:d.rounds.filter(r=>r.final[k]).map(r=>({x:Number(r.tag.slice(1)),y:r.final[k].p2_win,ci:r.final[k].p2_win_ci95}))})));$('scores').innerHTML='<tr><th>Policy</th>'+keys.map(k=>'<th>vs '+k+'</th>').join('')+'<th>Optimized early attack</th></tr>'+('<tr><th>Pure B</th>'+keys.map(k=>'<td>'+value(d.baseline?.[k])+'</td>').join('')+'<td>'+value(d.baseline_early)+'<br><small>B/CALL continuation menu</small></td></tr>')+d.rounds.map(r=>'<tr><th>'+r.tag+'</th>'+keys.map(k=>'<td>'+value(r.final[k])+'</td>').join('')+'<td>'+value(r.optimized)+'</td></tr>').join('');let selected=$('round').value;$('round').innerHTML=d.rounds.map(r=>'<option>'+r.tag+'</option>').join('');if(d.rounds.some(r=>r.tag===selected))$('round').value=selected;else if(d.rounds.length)$('round').value=d.rounds.at(-1).tag;curve();$('events').innerHTML='<tr><th>Round</th><th>Stage</th><th>State</th><th>Duration</th></tr>'+d.events.slice().reverse().map(e=>'<tr><td>'+e.meta+'</td><td>'+e.stage+'</td><td>'+e.status+'</td><td>'+(e.seconds?duration(e.seconds):'—')+'</td></tr>').join('');$('details').textContent=JSON.stringify({config:d.config,status:s,progress:p,latest:d.rounds.at(-1)},null,2);$('updated').textContent='Last refreshed '+new Date().toLocaleTimeString()+' · auto refresh 10 seconds';}
$('round').onchange=curve;async function refresh(){try{const response=await fetch('/api/state');if(!response.ok)throw Error(response.status);render(await response.json())}catch(e){$('error').textContent='Dashboard connection: '+e}}refresh();setInterval(refresh,10000);window.onresize=()=>data&&render(data);
</script>'''


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--port',type=int,default=18794)
    args=ap.parse_args();root=Path(args.root)
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload=json.dumps(state(root)).encode() if self.path=='/api/state' else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if self.path=='/api/state' else 'text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
