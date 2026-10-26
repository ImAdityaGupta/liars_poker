"""Small live dashboard for the fixed-menu third-decision coverage run."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>69-claim fixed-menu third-decision run</title>
<style>
body{font:16px system-ui,sans-serif;background:#101823;color:#e8f1fb;max-width:1100px;margin:35px auto;padding:0 20px}
h1{font-size:27px;margin:0 0 8px}h2{font-size:18px;margin:28px 0 8px}p,small{color:#a9bbce}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}
.card{background:#1b2a39;padding:16px;border-radius:12px}.label{color:#9eb2c7;font-size:13px}.value{font-size:25px;font-weight:700;margin-top:5px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px 9px;border-bottom:1px solid #304357;text-align:right}td:first-child,th:first-child{text-align:left}
svg{width:100%;height:240px;background:#172432;border-radius:12px}.muted{color:#99aab9}a{color:#6ed1dc}
</style>
<h1>69-claim fixed-menu third decisions</h1><p id="subtitle">Loading status…</p>
<div class="cards" id="cards"></div>
<h2>Accepted-root coverage of third-decision reach</h2><svg id="coverage" viewBox="0 0 1000 240"></svg>
<h2>Paired whole-game P1 win change versus M08+B</h2><svg id="score" viewBox="0 0 1000 240"></svg>
<h2>Snapshot evaluations</h2><table><thead><tr><th>Processed roots</th><th>Saved roots</th><th>B gain</th><th>J gain</th><th>B 95% CI</th><th>J 95% CI</th></tr></thead><tbody id="evaluations"></tbody></table>
<h2>Final fresh depth-one responder</h2>
<p>Each P1 policy faces a separately constructed whole-game P2 responder. These results are available only after the final snapshot.</p>
<table><thead><tr><th>P1 policy</th><th>P1 win</th><th>95% interval</th><th>Games</th></tr></thead><tbody id="fresh-d1"><tr><td colspan="4">Waiting for final evaluation.</td></tr></tbody></table>
<p id="fresh-d1-change"></p>
<h2>Recent roots</h2><table><thead><tr><th>Root</th><th>Saved</th><th>Seconds</th><th>R7 total seconds</th><th>CFR+ seconds</th><th>Held-out minimum guard</th></tr></thead><tbody id="recent"></tbody></table>
<p id="footer"></p>
<script>
const f=(x,d=2)=>Number.isFinite(+x)?(+x).toFixed(d):'—';
function chart(id,series,xmax,ymin,ymax,percent=false){const svg=document.getElementById(id);let s='';
 for(let i=0;i<5;i++){const y=205-i*42;s+=`<line x1="65" y1="${y}" x2="970" y2="${y}" stroke="#304357"/><text x="8" y="${y+4}" fill="#9eb2c7" font-size="12">${f(ymin+(ymax-ymin)*i/4,percent?2:3)}${percent?'%':''}</text>`}
 for(const [name,color,points] of series){if(!points.length)continue;let path=points.map(([x,y],i)=>`${i?'L':'M'}${65+905*x/Math.max(1,xmax)},${205-168*(y-ymin)/Math.max(1e-9,ymax-ymin)}`).join(' ');
 s+=`<path d="${path}" fill="none" stroke="${color}" stroke-width="2.5"/>`;
 for(const [x,y] of points){s+=`<circle cx="${65+905*x/Math.max(1,xmax)}" cy="${205-168*(y-ymin)/Math.max(1e-9,ymax-ymin)}" r="2.8" fill="${color}"/>`}
 s+=`<text x="${760}" y="${22+22*series.findIndex(z=>z[0]===name)}" fill="${color}" font-size="14">${name}</text>`}svg.innerHTML=s}
async function update(){try{const r=await fetch('/api/status?ts='+Date.now());const d=await r.json();
 const roots=d.roots||[],evals=d.evaluations||[];document.getElementById('subtitle').textContent=`${d.status||'waiting'} · menu ${(d.menu||[]).join(', ')} · updated ${d.updated_utc||'—'} · fixed M08 opening and first response`;
 const sec=roots.length?roots.reduce((a,r)=>a+(r.seconds||0),0)/roots.length:0;let reach=d.covered_reach||{},total=d.discovery_third_reach||{};
 const cards=[['Processed',`${d.processed||0} / ${d.root_budget||'—'}`],['Saved roots',d.accepted||0],['B third reach',f(100*(reach.B||0)/Math.max(1e-12,total.B||1),1)+'%'],['J third reach',f(100*(reach.J||0)/Math.max(1e-12,total.J||1),1)+'%'],['R7 third reach',f(100*(reach.R7||0)/Math.max(1e-12,total.R7||1),1)+'%'],['Mean root time',f(sec,1)+' s'],['Errors',(d.errors||[]).length]];
 document.getElementById('cards').innerHTML=cards.map(([k,v])=>`<div class="card"><div class="label">${k}</div><div class="value">${v}</div></div>`).join('');
 let cb=0,cj=0,cr=0,bs=[],js=[],rs=[];roots.forEach((x,i)=>{if(x.accepted){cb+=x.observed_mass_by_opponent?.B||0;cj+=x.observed_mass_by_opponent?.J||0;cr+=x.observed_mass_by_opponent?.R7||0}bs.push([i+1,cb]);js.push([i+1,cj]);rs.push([i+1,cr])});
 const ym=Math.max(.001,reach.B||0,reach.J||0,reach.R7||0)*100*1.1;
 chart('coverage',[['B','#68d6ad',bs.map(([x,y])=>[x,y*100])],['J','#f2b45b',js.map(([x,y])=>[x,y*100])],['R7','#84a6ff',rs.map(([x,y])=>[x,y*100])]],Math.max(10,d.root_budget||d.processed||10),0,ym,true);
 const evrows=evals.map(e=>{const b=e.fixed?.B||{},j=e.fixed?.J||{};return `<tr><td>${e.processed}</td><td>${e.accepted}</td><td>${f(100*b.paired_gain,4)} pp</td><td>${f(100*j.paired_gain,4)} pp</td><td>[${(b.paired_gain_ci95||[]).map(x=>f(100*x,4)).join(', ')}]</td><td>[${(j.paired_gain_ci95||[]).map(x=>f(100*x,4)).join(', ')}]</td></tr>`});
 document.getElementById('evaluations').innerHTML=evrows.join('')||'<tr><td colspan="6">First evaluation after the initial checkpoint.</td></tr>';
 const sb=evals.map(e=>[e.processed,100*(e.fixed?.B?.paired_gain||0)]),sj=evals.map(e=>[e.processed,100*(e.fixed?.J?.paired_gain||0)]);const vals=[...sb,...sj].map(x=>x[1]);const span=Math.max(.01,...vals.map(Math.abs))*1.2;
 chart('score',[['B','#68d6ad',sb],['J','#f2b45b',sj]],Math.max(10,d.root_budget||d.processed||10),-span,span,true);
 document.getElementById('recent').innerHTML=roots.slice(-10).reverse().map(x=>`<tr><td>${x.root.join(' → ')}</td><td>${x.accepted?'yes':'no'}</td><td>${f(x.seconds,1)}</td><td>${f((x.r7_prepare_seconds||0)+(x.streams?.train?.seconds_by_option?.R7||0)+(x.streams?.heldout?.seconds_by_option?.R7||0),1)}</td><td>${f(x.solve_seconds,2)}</td><td>${f(x.heldout?.min_p2_hand_guard_margin,4)}</td></tr>`).join('');
 if(d.final_evaluation){const mr=await fetch('/api/final-evaluation?ts='+Date.now());if(mr.ok){const m=await mr.json();const policies=[['M08+B',m.m08_fresh_d1],['M08+third-decision suffix',m.sparse_fresh_d1]];
 document.getElementById('fresh-d1').innerHTML=policies.map(([name,v])=>{const ci=v?.details?.p2_win_ci95||[];const games=(v?.details?.replicates||0)*(v?.details?.games_per_replicate||0);return `<tr><td>${name}</td><td>${f(100*v?.p1_win,4)}%</td><td>[${f(100*(1-ci[1]),4)}%, ${f(100*(1-ci[0]),4)}%]</td><td>${games.toLocaleString()}</td></tr>`}).join('');
 const change=100*(m.sparse_fresh_d1.p1_win-m.m08_fresh_d1.p1_win);document.getElementById('fresh-d1-change').textContent=`Suffix minus M08+B: ${change>=0?'+':''}${f(change,4)} percentage points. The separate fresh responders make this a noisy comparison.`;}}
 document.getElementById('footer').textContent=`Latest root: ${(d.last_root||[]).join(' → ')||'—'} · snapshot: ${d.latest_snapshot||'pending'} · Guard checks use sampled continuation values.`;
 }catch(e){document.getElementById('subtitle').textContent='Status unavailable: '+e}}
update();setInterval(update,10000);
</script></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, help="Final fresh depth-one metrics; defaults to final_evaluation/metrics.json beside status")
    parser.add_argument("--port", type=int, default=18792)
    args = parser.parse_args()
    metrics_path = args.metrics or args.status.parent / "final_evaluation" / "metrics.json"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/status"):
                try:
                    body = args.status.read_bytes()
                    code, mime = 200, "application/json"
                except FileNotFoundError:
                    body, code, mime = b'{}', 200, "application/json"
            elif self.path.startswith("/api/final-evaluation"):
                try:
                    body = metrics_path.read_bytes()
                    code, mime = 200, "application/json"
                except FileNotFoundError:
                    body, code, mime = b'{}', 404, "application/json"
            elif self.path in ("/", "/index.html"):
                body, code, mime = HTML.encode("utf-8"), 200, "text/html; charset=utf-8"
            else:
                body, code, mime = b"Not found", 404, "text/plain"
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    print(f"Serving {args.status} on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
