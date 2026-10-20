"""Read-only HTTP dashboard for an unattended CFR-69 meta run."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
from pathlib import Path
from urllib.parse import urlparse

PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CFR-69 opening meta run</title><style>
:root{color-scheme:dark;--bg:#10151d;--panel:#19222e;--line:#2b3948;--text:#e6edf5;--muted:#9cadbf;--blue:#69b7ff;--green:#51d6a0;--orange:#ffc66d;--red:#ff7777}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px system-ui,Segoe UI,sans-serif}main{max-width:1120px;margin:32px auto;padding:0 20px}h1{font-size:26px;margin:0 0 5px}.sub{color:var(--muted);margin-bottom:22px}.grid{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:12px}.card,section{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}.label{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.07em}.value{font-size:24px;font-weight:650;margin-top:8px}.small{font-size:13px;color:var(--muted);margin-top:4px}section{margin-top:14px}h2{font-size:17px;margin:0 0 12px}.chart{width:100%;height:210px}.event{display:grid;grid-template-columns:175px 1fr;gap:10px;padding:9px 0;border-top:1px solid var(--line)}.event time{color:var(--muted);font-variant-numeric:tabular-nums}.pill{color:var(--green)}.warn{color:var(--orange)}.bad{color:var(--red)}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{text-align:left;border-top:1px solid var(--line);padding:8px}th{color:var(--muted);font-size:12px}.foot{color:var(--muted);font-size:12px;margin:16px 0}@media(max-width:740px){.grid{grid-template-columns:repeat(2,1fr)}.event{grid-template-columns:1fr;gap:2px}}
</style></head><body><main><h1>CFR-69 opening meta-iteration</h1><div class="sub">Read-only observer · RTX 5090 · refreshes every 10 seconds · <span id="updated">connecting…</span></div>
<div class="grid"><div class="card"><div class="label">Run state</div><div class="value" id="state">—</div><div class="small" id="stage">—</div></div><div class="card"><div class="label">Time remaining</div><div class="value" id="remaining">—</div><div class="small" id="deadline">—</div></div><div class="card"><div class="label">Latest P2 win vs fresh D1</div><div class="value" id="score">—</div><div class="small" id="ci">—</div></div><div class="card"><div class="label">Last completed cycle</div><div class="value" id="cycle">—</div><div class="small">policy index / responder index</div></div></div>
<section><h2>Discovered exploitability by policy</h2><svg id="chart" class="chart" viewBox="0 0 1000 210" preserveAspectRatio="none" role="img" aria-label="Exploitability trend"></svg><div class="small">Eight-replicate estimate, one-sided depth-one discovered exploitability. The band is the replicate-based 95% interval.</div></section>
<section><h2>Scores</h2><div style="overflow:auto"><table><thead><tr><th>Policy</th><th>Responder</th><th>P2 win rate</th><th>D1 discovered exploitability</th><th>95% interval</th><th>Recorded</th></tr></thead><tbody id="scores"></tbody></table></div></section>
<section><h2>Recent run events</h2><div id="events"></div></section><div class="foot">Artifacts remain on the VM at <code>artifacts/cfr69_meta_20261020</code>. This dashboard only reads its logs and status files.</div></main>
<script>
const $=x=>document.getElementById(x), pct=x=>(100*x).toFixed(2)+'%';
function render(d){$('updated').textContent='updated '+new Date().toLocaleTimeString();$('state').textContent=d.run_state||'running';$('state').className='value '+(d.error?'bad':'pill');$('stage').textContent=d.current_stage||'between stages';$('deadline').textContent=d.deadline?new Date(d.deadline).toLocaleString():'deadline unavailable';
let sec=d.remaining_seconds;$('remaining').textContent=sec==null?'—':(sec<=0?'deadline passed':Math.floor(sec/3600)+'h '+Math.floor(sec%3600/60)+'m');
let s=d.scores||[];let last=s.at(-1);$('score').textContent=last?pct(last.d1_discovered_exploitability):'—';$('ci').textContent=last?'95% CI '+pct(last.ci[0])+'–'+pct(last.ci[1]):'waiting for next score';let cyc=d.last_cycle;$('cycle').textContent=cyc?('P'+cyc.policy+' / R'+cyc.responder):'none yet';
$('scores').innerHTML=s.slice().reverse().map(x=>`<tr><td>P${x.policy}</td><td>R${x.responder}</td><td>${pct(x.p2_win_probability)}</td><td>${pct(x.d1_discovered_exploitability)}</td><td>${pct(x.ci[0])}–${pct(x.ci[1])}</td><td>${new Date(x.utc).toLocaleTimeString()}</td></tr>`).join('')||'<tr><td colspan="6">No scores logged yet</td></tr>';
$('events').innerHTML=(d.events||[]).slice(-12).reverse().map(e=>`<div class="event"><time>${new Date(e.utc).toLocaleString()}</time><div><b>${e.event}</b> ${e.stage||''} ${e.meta_iteration!=null?'· meta iteration '+e.meta_iteration:''} ${e.message||''}</div></div>`).join('')||'<div class="small">Waiting for events</div>';draw(s)}
function draw(a){let svg=$('chart'),W=1000,H=210,p={l:55,r:20,t:14,b:32};svg.innerHTML='';if(!a.length)return;let vals=a.map(x=>x.d1_discovered_exploitability),lo=Math.max(0,Math.min(...a.map(x=>x.ci[0]))-.005),hi=Math.min(1,Math.max(...a.map(x=>x.ci[1]))+.005);if(hi<=lo)hi=lo+.01;let X=i=>p.l+(a.length<2?(W-p.l-p.r)/2:i*(W-p.l-p.r)/(a.length-1)),Y=v=>p.t+(hi-v)*(H-p.t-p.b)/(hi-lo);let el=(tag,attrs)=>{let n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let k in attrs)n.setAttribute(k,attrs[k]);svg.appendChild(n);return n};for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4,y=Y(v);el('line',{x1:p.l,y1:y,x2:W-p.r,y2:y,stroke:'#2b3948'});el('text',{x:2,y:y+4,fill:'#9cadbf','font-size':12}).textContent=(v*100).toFixed(1)+'%'}let pts=a.map((x,i)=>`${X(i)},${Y(x.d1_discovered_exploitability)}`).join(' ');el('polyline',{points:pts,fill:'none',stroke:'#69b7ff','stroke-width':3});a.forEach((x,i)=>{el('line',{x1:X(i),x2:X(i),y1:Y(x.ci[0]),y2:Y(x.ci[1]),stroke:'#51d6a0','stroke-width':3});el('circle',{cx:X(i),cy:Y(vals[i]),r:5,fill:'#69b7ff'});el('text',{x:X(i),y:H-7,fill:'#9cadbf','font-size':12,'text-anchor':'middle'}).textContent='P'+x.policy})}
async function tick(){let d;try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw new Error('HTTP '+r.status);d=await r.json()}catch(e){$('state').textContent='disconnected';$('stage').textContent=String(e);return}try{render(d)}catch(e){$('state').textContent='dashboard error';$('state').className='value bad';$('stage').textContent=String(e)}}tick();setInterval(tick,10000);
</script></body></html>'''


def snapshot(root: Path):
    def read(name, default):
        try:
            return json.loads((root / name).read_text(encoding='utf-8'))
        except Exception:
            return default
    manifest = read('unattended_manifest.json', {})
    status = read('unattended_latest_status.json', {})
    events = []
    try:
        for line in (root / 'unattended_progress.jsonl').read_text(encoding='utf-8').splitlines():
            try: events.append(json.loads(line))
            except json.JSONDecodeError: pass
    except OSError:
        pass
    scores_by_pair = {}
    for e in events:
        if e.get('event') == 'stage_complete' and str(e.get('stage', '')).startswith('eval_P'):
            try:
                label = e['stage'].split('_vs_')
                policy = int(label[0][6:]); responder = int(label[1][1:])
                result = e['result']
                scores_by_pair[(policy, responder)] = {
                    'utc': e['utc'], 'policy': policy, 'responder': responder,
                    'p2_win_probability': result['p2_win_probability'],
                    'd1_discovered_exploitability': result['d1_discovered_exploitability'],
                    'ci': result['d1_exploitability_ci95']}
            except (KeyError, ValueError, IndexError):
                pass
    run_started = next((e for e in reversed(events) if e.get('event') == 'run_started'), None)
    latest_start = next((e for e in reversed(events) if e.get('event') == 'stage_started'), None)
    latest_end = next((e for e in reversed(events) if e.get('event') in ('stage_complete', 'stage_failed')), None)
    active = latest_start if latest_start and latest_start['utc'] > (latest_end['utc'] if latest_end else (run_started['utc'] if run_started else '')) else None
    cycle = next((e for e in reversed(events) if e.get('event') == 'iteration_cycle_complete'), None)
    deadline = manifest.get('deadline_utc')
    try:
        from datetime import datetime
        remaining = (datetime.fromisoformat(deadline) - datetime.now(datetime.fromisoformat(deadline).tzinfo)).total_seconds()
    except Exception:
        remaining = None
    errors = [e for e in events if e.get('event') == 'run_stopped_with_error'
              and (not run_started or e['utc'] > run_started['utc'])]
    scores = sorted(scores_by_pair.values(), key=lambda x: x['utc'])
    return {'run_state': 'error' if errors else ('deadline reached' if remaining is not None and remaining <= 0 else 'running'),
            'error': bool(errors), 'started': manifest.get('started_utc'), 'deadline': deadline,
            'remaining_seconds': remaining, 'current_stage': active.get('stage') if active else status.get('stage'),
            'scores': scores, 'events': events[-40:],
            'last_cycle': ({'policy': cycle['policy'], 'responder': cycle['responder']} if cycle else None)}


class Handler(BaseHTTPRequestHandler):
    root: Path
    def do_GET(self):
        path = urlparse(self.path).path
        if path == '/api/status':
            body = json.dumps(snapshot(self.root)).encode()
            self.send_response(200); self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Cache-Control', 'no-store'); self.send_header('Content-Length', str(len(body)))
            self.end_headers(); self.wfile.write(body)
        elif path == '/':
            body = PAGE.encode()
            self.send_response(200); self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
        else:
            self.send_error(404)
    def log_message(self, fmt, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, default=Path('artifacts/cfr69_meta_20261020'))
    parser.add_argument('--port', type=int, default=18784)
    args = parser.parse_args()
    Handler.root = args.run_root.resolve()
    print(f'Read-only meta dashboard serving {Handler.root} on 127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
