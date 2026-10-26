"""Read-only rho dashboard. Reuse the R artifact reader and canvas renderer."""
import argparse
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.monitor_cfr69_r import state as r_state, read, HTML as R_HTML


def state(root):
    result = r_state(root)
    result['baseline'] = read(root/'evaluation_s/metrics.json')
    result['baseline_early'] = read(root/'evaluation_s/optimized_early_d1/metrics.json').get('optimized_early_D1')
    result['frozen_s'] = read(root/'frozen_s.json')
    result['columns'] = {n: read(root/n/'progress.json') for n in ('column_d1_s','column_b','column_j','column_s')}
    return result


STYLE = R_HTML.split('<style>')[1].split('</style>')[0]
CHART = R_HTML.split('function chart(')[1].split('\nfunction curve()')[0]
HTML = '''<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Rho | frozen hybrid continuation</title><style>''' + STYLE + '''</style>
<main><div class="eyebrow">69 CLAIMS / RHO SERIES</div><h1>Two P2 decisions with an S suffix</h1>
<p>S is the frozen hybrid average policy at <b>13,500</b>. Learn P2's first two decisions; use S2 thereafter.
Initial opponent menu: B, J, S1, exact CALL and D1(S). All scores are <b>P2 win rates</b>; higher is better.</p>
<div class="grid">
<div class="card"><div class="muted">Run state</div><div class="big" id="run">Connecting</div><div id="stage"></div></div>
<div class="card"><div class="muted">Current stage progress</div><div class="big" id="progress">—</div><div class="bar"><div class="fill" id="fill"></div></div><p id="rate"></p></div>
<div class="card"><div class="muted">Stage elapsed / GPU</div><div class="big" id="elapsed">—</div><div id="gpu"></div></div>
<div class="card"><div class="muted">Free disk / menu</div><div class="big" id="disk">—</div><div id="menu"></div></div></div><p id="error" class="error"></p>
<section><h2>Main diagnostic: optimized early play + own frozen D1</h2>
<p>Point 0 is complete S at 13,500. Later points are rho policies. For each target, build its own D1 continuation column,
optimize P1's first two decisions with that target fixed, then replay on independent deals.</p>
<p>The gold line is the historical R06 reference: <b>47.8048% [47.4680%, 48.1417%]</b>, n=65,536. It is not a paired comparison.
Error bars are 95% sampling CIs; they exclude continuation estimation and optimization error.</p>
<canvas id="main"></canvas><div id="diagnostics" class="scroll"></div></section>
<section><h2>Whole-game scores</h2><p>B/J and M02+B/M10+B remain fixed controls; they do not silently inherit S.</p>
<div id="legend"></div><canvas id="fixed"></canvas><div id="scores" class="scroll"></div></section>
<section><h2>CFR+ checkpoints <select id="round"></select></h2>
<p>2,000 updates per round: 2 × 32,768 deals/update for the first 1,000; 3 × 32,768 for the next 1,000.
Snapshots every 500 updates. Supporting own-D1 evaluations: 16,384 games at intermediate snapshots; 65,536 at the final snapshot.</p>
<canvas id="curve"></canvas><div id="curveNumbers" class="scroll"></div></section>
<section><h2>Pipeline</h2><div class="steps">
1. Build D1(S)'s full continuation column; measure S against optimized early play + D1(S).<br>
2. Build B, J and S1 columns against the same frozen S2. CALL is exact.<br>
3. Train rho01 with CFR+ and evaluate it.<br>
4. Build full D1(rho01)'s column, then measure optimized early play + own D1.<br>
5. Add the column to the menu and repeat. Old continuation columns are reused.</div>
<p>864,501 four-claim histories per column; 16 rollouts per compatible hand pair. Eight workers share a task queue.
Disk gates wait for space rather than deleting artifacts. These are attack scores, not exact exploitability.</p><div id="columns"></div></section>
<section><h2>Stage history</h2><div id="events" class="scroll"></div><details><summary>Settings and live details</summary><pre id="details"></pre></details></section><small id="updated"></small></main><script>
const $=id=>document.getElementById(id),colors=['#60ddba','#69adff','#e7bc69','#d298ed','#ff8996'];let data;
const pct=x=>(100*x).toFixed(4)+'%',duration=s=>s>=3600?(s/3600).toFixed(2)+' h':(s/60).toFixed(1)+' min';
const val=m=>m?pct(m.p2_win)+'<br><small>['+m.p2_win_ci95.map(pct).join(', ')+'] · n='+m.games.toLocaleString()+'</small>':'Pending';
const tab=(headers,rows)=>'<table><tr>'+headers.map(x=>'<th>'+x+'</th>').join('')+'</tr>'+rows.map(r=>'<tr>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</table>';
function chart(''' + CHART + '''
function curve(){if(!data)return;let r=data.rounds.find(r=>r.tag===$('round').value);chart('curve',[{color:colors[0],points:(r?.curve||[]).map(p=>({x:p.update,y:p.p2_win,ci:p.p2_win_ci95}))}]);$('curveNumbers').innerHTML=tab(['CFR+ update','P2 wins vs own D1 · 95% CI'],(r?.curve||[]).map(p=>[p.update,val(p)]));}
function render(d){data=d;let s=d.status,p=d.progress,done=p.completed??p.games??0,total=p.total??1;
$('run').textContent=s.status||'Preparing';$('stage').textContent=(s.meta?'rho'+String(s.meta).padStart(2,'0')+' · ':'S baseline · ')+(s.stage||'Checks');
$('progress').textContent=done.toLocaleString()+' / '+total.toLocaleString();$('fill').style.width=Math.min(100,100*done/total)+'%';
$('elapsed').textContent=duration(Math.max(0,d.now-(s.started||d.now)));$('gpu').textContent=d.gpu;$('disk').textContent=d.free_gib.toFixed(1)+' GiB';
$('menu').textContent=(s.menu_options||5)+' menu options';$('error').textContent=s.error||'';
$('rate').textContent=p.seconds&&done?((done-(p.reused_roots||0))/p.seconds).toFixed(1)+' histories/s':p.status||'';
let rows=[{tag:'S 13500',x:0,final:d.baseline,optimized:d.baseline_early},...d.rounds.map((r,i)=>({...r,x:i+1}))];
let main=rows.filter(r=>r.optimized).map(r=>({x:r.x,y:r.optimized.p2_win,ci:r.optimized.p2_win_ci95}));
chart('main',[{color:colors[0],points:main},{color:colors[2],points:[{x:0,y:.478048},{x:Math.max(1,d.rounds.length),y:.478048}]}]);
$('diagnostics').innerHTML=tab(['Policy','P2 wins vs optimized early + own D1 · 95% CI'],rows.map(r=>[r.tag,val(r.optimized)]));
let keys=['B','J','M02','M10','D1'];$('legend').innerHTML=keys.map((k,i)=>'<span style="color:'+colors[i]+';margin-right:20px">● '+k+'</span>').join('');
chart('fixed',keys.map((k,i)=>({color:colors[i],points:rows.filter(r=>r.final?.[k]).map(r=>({x:r.x,y:r.final[k].p2_win,ci:r.final[k].p2_win_ci95}))})));
$('scores').innerHTML=tab(['Policy',...keys.map(k=>'vs '+k)],rows.map(r=>[r.tag,...keys.map(k=>val(r.final?.[k]))]));
let selected=$('round').value;$('round').innerHTML=d.rounds.map(r=>'<option>'+r.tag+'</option>').join('');if(d.rounds.some(r=>r.tag===selected))$('round').value=selected;else if(d.rounds.length)$('round').value=d.rounds.at(-1).tag;curve();
$('columns').innerHTML=tab(['Initial column','Status','Histories'],Object.entries(d.columns).map(([n,p])=>[n,p.status||'Pending',(p.completed||0).toLocaleString()+' / 864,501']));
$('events').innerHTML=tab(['Round','Stage','State','Duration'],d.events.slice().reverse().map(e=>[e.meta,e.stage,e.status,e.seconds?duration(e.seconds):'—']));
$('details').textContent=JSON.stringify({config:d.config,status:s,progress:p,latest:d.rounds.at(-1)},null,2);$('updated').textContent='Last refreshed '+new Date().toLocaleTimeString()+' · refresh every 10 seconds';}
$('round').onchange=curve;async function refresh(){try{let r=await fetch('/api/state',{signal:AbortSignal.timeout(20000)});if(!r.ok)throw Error(r.status);render(await r.json())}catch(e){$('error').textContent='Dashboard connection: '+e}finally{setTimeout(refresh,10000)}}refresh();window.onresize=()=>data&&render(data);
</script>'''


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--port',type=int,default=18801)
    args=ap.parse_args()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            api=self.path=='/api/state'
            payload=json.dumps(state(args.root)).encode() if api else HTML.encode()
            self.send_response(200);self.send_header('Content-Type','application/json' if api else 'text/html; charset=utf-8')
            if 'gzip' in self.headers.get('Accept-Encoding',''):
                payload=gzip.compress(payload);self.send_header('Content-Encoding','gzip')
            self.send_header('Content-Length',str(len(payload)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(payload)
        def log_message(self,*args):pass
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()


if __name__=='__main__':main()
