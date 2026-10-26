"""Read-only dashboard for the bounded hybrid recipe screen."""
import argparse,json,time
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer


def read(path,default=None):
    try:return json.loads(path.read_text())
    except (OSError,ValueError):return default


def state(root):
    arms=[]
    for p in sorted((root/'arms').glob('*')):
        points=[]
        for ev in sorted((p/'evaluations').glob('*i')):
            metrics=read(ev/'metrics.json',{})
            if metrics:points.append(dict(label=ev.name,metrics=metrics))
        arms.append(dict(name=p.name,status=read(p/'status.json',{}),points=points))
    return dict(status=read(root/'status.json',{}),average_status=read(root/'average/status.json',{}),
        average=read(root/'average/results.json',{}),arms=arms,paired=read(root/'paired_results.json',{}),
        review=read(root/'review.json',{}),now=time.time())


HTML='''<!doctype html><meta charset="utf-8"><title>Hybrid recipe screen</title>
<style>body{background:#101925;color:#e4edf5;font:15px system-ui;margin:30px auto;max-width:1200px;padding:0 20px}h1{color:#77ddc7}section{background:#192636;padding:20px;border-radius:12px;margin:18px 0}td,th{text-align:left;padding:9px;border-bottom:1px solid #35465b}table{width:100%;border-collapse:collapse}small,p{color:#aebfd2}canvas{width:100%;height:280px}pre{white-space:pre-wrap}a{color:#8fd6ff}</style>
<h1>Hybrid suffix: recipe screen</h1><p>M10 fixed for P1; adaptive tabular/neural P2. All scores below are P1 wins, higher is better. Error bars: 95% game-sampling CIs. Fresh D1 is a restricted attack, not exact exploitability.</p>
<section><h2 id="status">Connecting</h2><p id="progress"></p><p id="error"></p></section>
<section><h2>Frozen averaging</h2><table id="average"></table></section>
<section><h2>Training forks: fresh D1</h2><canvas id="plot"></canvas><table id="arms"></table></section>
<section><h2>Review points</h2><pre id="review"></pre></section><p id="updated"></p>
<script>
const $=x=>document.getElementById(x),pct=x=>(100*x).toFixed(3)+'%',val=m=>m?pct(m.win)+' ['+m.ci95.map(pct).join(', ')+']':'Pending';
function graph(arms){let c=$('plot'),d=devicePixelRatio,w=c.clientWidth,h=280;c.width=w*d;c.height=h*d;let x=c.getContext('2d');x.scale(d,d);let pts=arms.flatMap(a=>a.points.map(p=>({name:a.name,i:Number(p.label.slice(0,-1)),m:p.metrics.P1_fresh_D1}))).filter(p=>p.m);if(!pts.length)return;let low=Math.floor(Math.min(...pts.map(p=>p.m.ci95[0]))*200)/200-.0025,high=Math.ceil(Math.max(...pts.map(p=>p.m.ci95[1]))*200)/200+.0025,lo=Math.min(...pts.map(p=>p.i)),hi=Math.max(lo+1,...pts.map(p=>p.i)),X=i=>75+(i-lo)/(hi-lo)*(w-110),Y=v=>230-(v-low)/(high-low)*205; x.font='12px system-ui';for(let j=0;j<5;j++){let v=low+j*(high-low)/4;x.fillStyle='#afc1d2';x.fillText(pct(v),5,Y(v)+4);x.strokeStyle='#35465b';x.beginPath();x.moveTo(70,Y(v));x.lineTo(w-20,Y(v));x.stroke()}let colors=['#70dbbd','#efc36b','#b49bea','#f18599','#69b6f0','#e79b68'];arms.forEach((a,j)=>{let ps=pts.filter(p=>p.name===a.name);x.strokeStyle=x.fillStyle=colors[j%6];x.beginPath();ps.forEach((p,k)=>k?x.lineTo(X(p.i),Y(p.m.win)):x.moveTo(X(p.i),Y(p.m.win)));x.stroke();ps.forEach(p=>{x.beginPath();x.moveTo(X(p.i),Y(p.m.ci95[0]));x.lineTo(X(p.i),Y(p.m.ci95[1]));x.stroke();x.beginPath();x.arc(X(p.i),Y(p.m.win),4,0,7);x.fill()});x.fillText(a.name,75+j*145,265)})}
async function tick(){try{let d=await(await fetch('/data')).json();$('status').textContent=(d.status.status||'Preparing')+' · '+(d.status.stage||'');$('progress').textContent=d.status.stage==='average'?JSON.stringify(d.average_status):'Each training arm: 250 updates; publications at +125 and +250. Original run is checkpointed and paused.';$('error').textContent=d.status.error||'';$('average').innerHTML='<tr><th>Arm</th><th>Fresh D1 [95% CI]</th><th>Frozen current P2 [95% CI]</th><th>Fit seconds</th></tr>'+Object.entries(d.average).map(([k,v])=>'<tr><td>'+k+'</td><td>'+val(v.metrics?.fresh_D1)+'</td><td>'+val(v.metrics?.frozen_current_P2)+'</td><td>'+(v.fit_seconds?.toFixed(1)||'—')+'</td></tr>').join('');$('arms').innerHTML='<tr><th>Arm / state</th><th>Updates / 250</th><th>Fresh D1 [95% CI]</th><th>Paired win-rate difference [95% CI]</th><th>P1/P2 roots</th></tr>'+d.arms.map(a=>{let p=a.points.at(-1),m=p?.metrics.P1_fresh_D1,delta=d.paired[a.name+'/'+p?.label]?.P1_fresh_D1?.paired_vs_control;return '<tr><td>'+a.name+' · '+(a.status.status||'queued')+'</td><td>'+((a.status.iteration||0)-(a.status.fork_start||a.status.iteration||0))+'</td><td>'+val(m)+'</td><td>'+(delta?val(delta):'Pending paired summary')+'</td><td>'+(a.status.last_roots||[]).map(x=>x.toLocaleString()).join(' / ')+'</td></tr>'}).join('');graph(d.arms);$('review').textContent=JSON.stringify(d.review,null,2);$('updated').textContent='Refreshed '+new Date().toLocaleTimeString()}catch(e){$('error').textContent=String(e)}}tick();setInterval(tick,10000);
</script>'''


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=18798);a=p.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload=json.dumps(state(a.root)).encode() if self.path.startswith('/data') else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if self.path.startswith('/data') else 'text/html; charset=utf-8');self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
