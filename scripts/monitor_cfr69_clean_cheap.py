"""Read-only dashboard for the clean cheap-responder P-series."""
from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from monitor_cfr69_guarded_resolve import snapshot


def live_snapshot(root: Path) -> dict:
    data = snapshot(root)
    last = data['events'][-1] if data['events'] else {}
    if last.get('event') == 'root_solved':
        # The runner updates status.json during column collection but emits
        # solve progress only as events. Do not show stale collection progress.
        data['state'] = 'solving_roots'
        data['completed_roots'] = last['completed_roots']
        data['total_roots'] = last['total_roots']
        data['meta_iteration'] = last['meta_iteration']
    elif last.get('event', '').startswith('evaluation_replicate'):
        data['state'] = 'evaluating_fresh_responder'
    if (root / 'PAUSED_FOR_OPTIMIZATION').exists():
        data['state'] = 'paused'
        data['stage'] = 'worker paused for R1 batching and parallelism review'
    if (root / 'RESTARTING').exists():
        data['state'] = 'restarting'
        data['stage'] = 'worker exited; supervisor will resume saved artifacts'
    if (root / 'SUPERVISOR_STOPPED').exists():
        data['state'] = 'stopped'
        data['stage'] = 'supervisor stopped after repeated short failures'
    return data


PAGE = r'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Clean cheap P-series</title><style>
body{margin:0;background:#10151d;color:#e6edf5;font:15px system-ui,Segoe UI,sans-serif}main{max-width:1100px;margin:30px auto;padding:0 18px}h1{margin:0 0 6px}.muted{color:#a4b3c4}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card,section{background:#19222e;border:1px solid #2b3948;border-radius:12px;padding:15px}.label{color:#a4b3c4;font-size:12px;text-transform:uppercase}.val{font-size:23px;font-weight:650;margin-top:6px}section{margin:12px 0}h2{font-size:17px;margin:0 0 12px}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-top:1px solid #2b3948}th{color:#a4b3c4}code{overflow-wrap:anywhere}.green{color:#51d6a0}.amber{color:#ffc66d}.red{color:#ff7777}svg{width:100%;height:auto;max-height:280px}.event{padding:6px 0;border-top:1px solid #2b3948}@media(max-width:700px){.grid{grid-template-columns:repeat(2,1fr)}}
</style></head><body><main><h1>Clean cheap responder P-series</h1><div class="muted">P22+B baseline · 100 guarded response roots · corrected full depth-one attacker per iteration · cheap continuation columns from R1 · refreshes every 10 seconds</div><div class="grid"><div class="card"><div class="label">Run state</div><div class="val" id="state">Connecting</div><div class="muted" id="stage"></div></div><div class="card"><div class="label">Latest policy</div><div class="val" id="policy">P0</div><div class="muted" id="menu"></div></div><div class="card"><div class="label">Root progress</div><div class="val" id="roots">—</div><div class="muted" id="option"></div></div><div class="card"><div class="label">P1 wins vs fresh D1</div><div class="val" id="score">—</div><div class="muted" id="ci"></div></div></div><section><h2>P1 win rate against each policy's own fresh depth-one attacker</h2><svg id="chart" viewBox="0 0 760 270" role="img" aria-label="P1 score with 95% confidence intervals by meta iteration"></svg><p class="muted">P0 is P22+B. Blue whiskers are 95% game-sampling confidence intervals; they do not include attacker-construction uncertainty. Higher is better. Each policy faces its own fresh approximate attacker.</p></section><section><h2>Completed evaluations</h2><div style="overflow:auto"><table><thead><tr><th>Policy</th><th>P1 win vs fresh D1</th><th>95% game-sampling CI</th><th>Mean TV from B</th><th>Mean guard entry</th></tr></thead><tbody id="rows"></tbody></table></div></section><section><h2>Recent progress</h2><div id="events"></div></section><p class="muted">Run artifacts: <code id="path"></code></p></main><script>
const $=id=>document.getElementById(id),pct=x=>(100*x).toFixed(3)+'%',esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function scoreRow(label,s,tv,entry){if(!s)return '';const ci=s.p2_win_ci95||[];const p=1-s.p2_win_probability;const range=ci.length===2?`${pct(1-ci[1])}–${pct(1-ci[0])}`:'—';return `<tr><td>${label}</td><td>${pct(p)}</td><td>${range}</td><td>${tv==null?'—':pct(tv)}</td><td>${entry==null?'—':pct(entry)}</td></tr>`}
function niceStep(raw){const power=10**Math.floor(Math.log10(raw)),scaled=raw/power;return ([1,2,2.5,5,10].find(v=>v>=scaled)||10)*power}
function chart(items){
  const svg=$('chart'),W=760,H=270,L=64,R=22,T=22,B=42;
  svg.replaceChildren();if(!items.length)return;
  const points=items.map(it=>{const s=it.s,ci=s.p2_win_ci95||[],value=100*(1-s.p2_win_probability);return {label:it.label,value,low:ci.length===2?100*(1-ci[1]):value,high:ci.length===2?100*(1-ci[0]):value}});
  const minimum=Math.min(...points.map(p=>p.low)),maximum=Math.max(...points.map(p=>p.high));
  const padding=Math.max(.1,(maximum-minimum)*.12),step=niceStep((maximum-minimum+2*padding)/5);
  const lower=Math.floor((minimum-padding)/step)*step,upper=Math.max(lower+step,Math.ceil((maximum+padding)/step)*step);
  const x=i=>L+(W-L-R)*(items.length===1?0.5:i/(items.length-1));
  const y=v=>T+(H-T-B)*(upper-v)/(upper-lower);
  const node=(tag,attrs)=>{const n=document.createElementNS('http://www.w3.org/2000/svg',tag);for(const [k,v] of Object.entries(attrs))n.setAttribute(k,v);svg.appendChild(n);return n};
  const digits=Math.min(3,(String(step).split('.')[1]||'').length);
  for(let i=0,n=Math.round((upper-lower)/step);i<=n;i++){
    const value=lower+i*step,yy=y(value);
    node('line',{x1:L,x2:W-R,y1:yy,y2:yy,stroke:'#334252'});
    const t=node('text',{x:L-10,y:yy+4,fill:'#a4b3c4','font-size':12,'text-anchor':'end'});
    t.textContent=value.toFixed(digits)+'%';
  }
  points.forEach((p,i)=>{const xx=x(i),top=y(p.high),bottom=y(p.low);
    node('line',{x1:xx,x2:xx,y1:top,y2:bottom,stroke:'#8ec8ff','stroke-width':2.5});
    node('line',{x1:xx-7,x2:xx+7,y1:top,y2:top,stroke:'#8ec8ff','stroke-width':2.5});
    node('line',{x1:xx-7,x2:xx+7,y1:bottom,y2:bottom,stroke:'#8ec8ff','stroke-width':2.5});
  });
  node('polyline',{points:points.map((p,i)=>`${x(i)},${y(p.value)}`).join(' '),fill:'none',stroke:'#51d6a0','stroke-width':3});
  const labelEvery=Math.ceil(items.length/12);
  points.forEach((p,i)=>{const dot=node('circle',{cx:x(i),cy:y(p.value),r:5,fill:'#51d6a0'});
    const title=document.createElementNS('http://www.w3.org/2000/svg','title');
    title.textContent=`${p.label}: ${p.value.toFixed(3)}% [${p.low.toFixed(3)}%, ${p.high.toFixed(3)}%]`;dot.appendChild(title);
    if(i%labelEvery===0||i===items.length-1){const t=node('text',{x:x(i),y:H-9,fill:'#a4b3c4','font-size':12,'text-anchor':'middle'});t.textContent=p.label}
  });
}
function render(d){$('state').textContent=d.state||'running';$('stage').textContent=d.stage||'starting';$('policy').textContent='P'+(d.iterations||[]).length;$('menu').textContent=(d.menu||[]).join(' · ');$('roots').textContent=d.completed_roots==null?'—':`${d.completed_roots} / ${d.total_roots||100}`;$('option').textContent=d.option||'';const last=(d.iterations||[]).at(-1)?.responder||d.baseline;$('score').textContent=last?pct(1-last.p2_win_probability):'—';const ci=last?.p2_win_ci95;$('ci').textContent=ci?`95% CI ${pct(1-ci[1])}–${pct(1-ci[0])}`:'Waiting for baseline';const items=[];if(d.baseline)items.push({label:'P0',s:d.baseline});(d.iterations||[]).forEach(q=>items.push({label:'P'+q.meta_iteration,s:q.responder}));chart(items);$('rows').innerHTML=scoreRow('P0 · P22+B',d.baseline,null,null)+(d.iterations||[]).map(q=>scoreRow('P'+q.meta_iteration,q.responder,q.mean_tv,q.mean_enter)).join('')||'<tr><td colspan="5">Baseline evaluation in progress</td></tr>';$('events').innerHTML=(d.events||[]).slice(-12).reverse().map(e=>`<div class="event"><span class="muted">${esc(e.utc?.slice(11,19)||'')}</span> ${esc(e.event)} ${e.completed_roots==null?'':esc(e.completed_roots+'/'+e.total_roots)} ${e.option?'· '+esc(e.option):''}</div>`).join('');$('path').textContent=d.run_root||''}
async function tick(){try{const r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);render(await r.json())}catch(e){$('state').textContent='Disconnected';$('stage').textContent=String(e)}}tick();setInterval(tick,10000);
</script></body></html>'''


class Handler(BaseHTTPRequestHandler):
    root = Path('.')

    def do_GET(self):
        if self.path == '/api/status':
            body = json.dumps(live_snapshot(self.root)).encode()
            kind = 'application/json'
        elif self.path == '/':
            body = PAGE.encode()
            kind = 'text/html; charset=utf-8'
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', kind)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', type=Path, required=True)
    ap.add_argument('--port', type=int, default=18787)
    args = ap.parse_args()
    Handler.root = args.run_root.resolve()
    print(f'Clean cheap dashboard {Handler.root} on 127.0.0.1:{args.port}', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), Handler).serve_forever()
