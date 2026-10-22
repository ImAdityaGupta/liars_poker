"""Read-only dashboard for the guarded 69-claim response experiment."""
from __future__ import annotations
import argparse, json
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

PAGE = r'''<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Guarded CFR-69 resolver</title><style>
body{margin:0;background:#10151d;color:#e6edf5;font:15px system-ui,Segoe UI,sans-serif}main{max-width:1100px;margin:30px auto;padding:0 18px}h1{margin:0 0 6px}.muted{color:#9cadbf}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:18px 0}.card,section{background:#19222e;border:1px solid #2b3948;border-radius:12px;padding:15px}.label{color:#9cadbf;font-size:12px;text-transform:uppercase}.val{font-size:23px;font-weight:650;margin-top:6px}section{margin:12px 0}h2{font-size:17px;margin:0 0 12px}.event{padding:8px 0;border-top:1px solid #2b3948}.green{color:#51d6a0}.amber{color:#ffc66d}.red{color:#ff7777}table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-top:1px solid #2b3948}th{color:#9cadbf}code{overflow-wrap:anywhere}@media(max-width:700px){.grid{grid-template-columns:repeat(2,1fr)}}</style></head><body><main><h1>Guarded P22 + first-response resolver</h1><div class="muted">RTX 5090 · guarded arm only · B fallback outside balanced 100-root panel · auto-refresh 10s · <span id="updated">connecting</span></div><div class="grid"><div class="card"><div class="label">Run state</div><div class="val" id="state">—</div><div class="muted" id="stage"></div></div><div class="card"><div class="label">Time remaining</div><div class="val" id="remaining">—</div><div class="muted" id="deadline"></div></div><div class="card"><div class="label">Meta iteration</div><div class="val" id="meta">—</div><div class="muted" id="menu"></div></div><div class="card"><div class="label">Root progress</div><div class="val" id="roots">—</div><div class="muted" id="option"></div></div></div><section><h2>Fresh depth-one responder</h2><div id="score">Waiting for the baseline score</div><p class="muted">One-sided discovered exploitability. This is not exact exploitability.</p></section><section><h2>Completed iterations</h2><div style="overflow:auto"><table><thead><tr><th>Iteration</th><th>P2 win vs fresh D1</th><th>Discovered exploitability</th><th>Mean P1 TV from B</th><th>Mean guard entry</th><th>Time</th></tr></thead><tbody id="rows"></tbody></table></div></section><section><h2>Recent events</h2><div id="events"></div></section><p class="muted">Run artifacts: <code id="path"></code>. This dashboard only reads run files.</p></main><script>
const $=x=>document.getElementById(x),pct=x=>(100*x).toFixed(2)+'%';function render(d){$('updated').textContent='updated '+new Date().toLocaleTimeString();$('state').textContent=d.state||'running';$('state').className='val '+(d.state==='error'?'red':d.state==='deadline_reached'?'green':'amber');$('stage').textContent=d.stage||'starting';let s=d.remaining_seconds;$('remaining').textContent=s==null?'—':s<=0?'deadline passed':Math.floor(s/3600)+'h '+Math.floor(s%3600/60)+'m';$('deadline').textContent=d.deadline?new Date(d.deadline).toLocaleString():'';$('meta').textContent=d.meta_iteration==null?'—':d.meta_iteration;$('menu').textContent=(d.menu||[]).join(' · ');$('roots').textContent=d.completed_roots==null?'—':d.completed_roots+' / '+(d.total_roots||100);$('option').textContent=d.option?d.option+(d.current_root?' · root '+d.current_root.join(','):''):'';$('score').textContent=d.baseline?('Baseline P2 win '+pct(d.baseline.p2_win_probability)+' · discovered exploitability '+pct(d.baseline.d1_discovered_exploitability)):'Waiting for baseline score';$('rows').innerHTML=(d.iterations||[]).slice().reverse().map(x=>`<tr><td>${x.meta_iteration}</td><td>${pct(x.responder.p2_win_probability)}</td><td>${pct(x.responder.d1_discovered_exploitability)}</td><td>${pct(x.mean_tv)}</td><td>${pct(x.mean_enter)}</td><td>${new Date(x.utc).toLocaleTimeString()}</td></tr>`).join('')||'<tr><td colspan="6">No completed solve yet</td></tr>';$('events').innerHTML=(d.events||[]).slice(-15).reverse().map(e=>`<div class="event"><span class="muted">${new Date(e.utc).toLocaleString()}</span> <b>${e.event}</b> ${e.meta_iteration?'· meta '+e.meta_iteration:''} ${e.root?'· root '+e.root.join(','):''} ${e.option||''} ${e.error||''}</div>`).join('')||'Waiting for events';$('path').textContent=d.run_root||''}
// The stored legacy CI field contains P2 win-rate bounds. The API also
// supplies correctly named P2-win and discovered-exploitability bounds.
const renderWithoutCI=render;
render=function(d){
  renderWithoutCI(d);
  const win=s=>s.p2_win_ci95?.length===2?` [${pct(s.p2_win_ci95[0])}, ${pct(s.p2_win_ci95[1])}]`:'';
  const found=s=>s.d1_discovered_exploitability_ci95?.length===2?` [${pct(s.d1_discovered_exploitability_ci95[0])}, ${pct(s.d1_discovered_exploitability_ci95[1])}]`:'';
  if(d.baseline){
    $('score').textContent=`Baseline P2 win ${pct(d.baseline.p2_win_probability)}${win(d.baseline)} · discovered exploitability ${pct(d.baseline.d1_discovered_exploitability)}${found(d.baseline)}`;
  }
  $('remaining').closest('.card').querySelector('.label').textContent='Evaluation games';
  const evaluated=(d.iterations||[]).at(-1)?.responder||d.baseline;
  $('remaining').textContent=evaluated?Number(evaluated.replicates*evaluated.games_per_replicate).toLocaleString():'—';
  $('deadline').textContent=evaluated?`${evaluated.replicates} replicates × ${evaluated.games_per_replicate} games`:'per policy';
  $('rows').innerHTML=(d.iterations||[]).slice().reverse().map(x=>`<tr><td>${x.meta_iteration}</td><td>${pct(x.responder.p2_win_probability)}<br><small class="muted">95% CI${win(x.responder)}</small></td><td>${pct(x.responder.d1_discovered_exploitability)}<br><small class="muted">95% CI${found(x.responder)}</small></td><td>${pct(x.mean_tv)}</td><td>${pct(x.mean_enter)}</td><td>${new Date(x.utc).toLocaleTimeString()}</td></tr>`).join('')||'<tr><td colspan="6">No completed solve yet</td></tr>';
};
async function tick(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);render(await r.json())}catch(e){$('state').textContent='disconnected';$('stage').textContent=String(e)}}tick();setInterval(tick,10000);
</script></body></html>'''
PAGE = PAGE.replace('Time remaining', 'Evaluation games')

def normalized_score(score):
    if not score:
        return score
    # The runner's legacy key was named for exploitability but stores the P2
    # win-rate interval. Keep raw artifacts intact and expose both units here.
    ci = score.get('p2_win_ci95', score.get('d1_exploitability_ci95'))
    if not isinstance(ci, list) or len(ci) != 2:
        return score
    return {**score, 'p2_win_ci95': ci,
            'd1_discovered_exploitability_ci95': [float(x)-0.5 for x in ci]}


def snapshot(root):
    def read(path, default):
        try:return json.loads((root/path).read_text(encoding='utf-8'))
        except Exception:return default
    status=read('status.json',{}); manifest=read('manifest.json',{})
    events=[]
    try:
        for line in (root/'progress.jsonl').read_text(encoding='utf-8').splitlines():
            try:events.append(json.loads(line))
            except Exception:pass
    except OSError:pass
    iterations=[]
    for p in sorted(root.glob('iteration_*/summary.json')):
        row=read(p.relative_to(root),{})
        if row.get('responder'):
            enters=[x['mean_enter_probability'] for x in row.get('roots',[])
                    if x.get('mean_enter_probability') is not None]
            iterations.append({**row,'responder':normalized_score(row['responder']),
                               'mean_tv':sum(x['p1_tv_from_B'] for x in row.get('roots',[]))/max(1,len(row.get('roots',[]))),
                               'mean_enter':sum(enters)/len(enters) if enters else None})
    baseline=normalized_score(read('baseline.json',None) or
                              next((e.get('score') for e in events if e.get('event')=='baseline_score'),None))
    deadline=manifest.get('deadline_utc')
    try:remaining=(datetime.fromisoformat(deadline)-datetime.now(timezone.utc)).total_seconds()
    except Exception:remaining=None
    last=events[-1] if events else {}
    return {'state':status.get('stage','starting'),'stage':last.get('event',status.get('stage')),
            'remaining_seconds':remaining,'deadline':deadline,'meta_iteration':status.get('meta_iteration'),
            'completed_roots':status.get('completed_roots'),'total_roots':status.get('total_roots'),
            'menu':status.get('menu',[]),'option':last.get('option',status.get('new_option')),
            'current_root':last.get('root'),'baseline':baseline,
            'iterations':iterations,'events':events[-60:],'run_root':str(root)}

class Handler(BaseHTTPRequestHandler):
    root=Path('.')
    def do_GET(self):
        if urlparse(self.path).path=='/api/status':
            body=json.dumps(snapshot(self.root)).encode(); self.send_response(200)
            self.send_header('Content-Type','application/json');self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        elif urlparse(self.path).path=='/':
            body=PAGE.encode();self.send_response(200);self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
        else:self.send_error(404)
    def log_message(self,*args):pass

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--run-root',type=Path,default=Path('artifacts/cfr69_guarded_first_response_run_20261020'));ap.add_argument('--port',type=int,default=18785);a=ap.parse_args()
    Handler.root=a.run_root.resolve();print(f"Guarded resolver dashboard {Handler.root} on 127.0.0.1:{a.port}",flush=True)
    ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
