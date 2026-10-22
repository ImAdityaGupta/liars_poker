"""Small read-only dashboard for the first 69-claim nested meta iteration."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path


HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>69-claim nested iteration</title>
<style>
body{margin:0;background:#101820;color:#e8edf0;font:15px system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:26px 18px 60px}h1{font-size:26px;margin:0 0 8px}
p{color:#aebdc7;line-height:1.5}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
.card{background:#1b2832;border:1px solid #31424c;border-radius:12px;padding:18px}
h2{font-size:17px;margin:0 0 14px}.big{font-size:26px;font-weight:650}.sub{color:#aebdc7;font-size:13px;margin-top:7px}
.bar{height:13px;border-radius:9px;background:#35444d;overflow:hidden;margin:14px 0 7px}
.fill{height:100%;background:#5ad3af;width:0}.state{color:#5ad3af;font-weight:650}
table{border-collapse:collapse;width:100%;margin-top:10px}td,th{padding:8px;border-bottom:1px solid #34434d;text-align:left}
small{color:#91a4ae}a{color:#7ad9bd}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
svg{display:block;width:100%;height:auto;background:#14212a;border-radius:8px;margin-top:12px}
</style></head><body><main><h1>69-claim nested iteration</h1>
<p>Continuation values, batched shallow CFR+, and fresh depth-one evaluation.</p>
<p id="updated">Loading…</p><div class="grid">
<section class="card"><h2>Leaf table</h2><div class="big" id="table-count">—</div>
<div class="bar"><div class="fill" id="table-bar"></div></div><div class="state" id="table-state">—</div>
<div class="sub" id="table-detail">—</div></section>
<section class="card"><h2>CFR+ solve</h2><div class="big" id="solve-count">Pending</div>
<div class="bar"><div class="fill" id="solve-bar"></div></div><div class="state" id="solve-state">—</div>
<div class="sub" id="solve-detail">—</div></section>
<section class="card"><h2>Evaluation</h2><div class="big" id="eval-title">Pending</div>
<div class="state" id="eval-state">—</div><div class="sub" id="eval-detail">—</div></section>
</div>
<section class="card" style="margin-top:14px"><h2>P1 loss to a fresh depth-one P2 responder across CFR+ iterations</h2>
<div class="sub" id="sweep-state">Waiting for snapshot scores.</div><svg id="within-plot" viewBox="0 0 820 320" role="img" aria-label="Depth-one exploitability by CFR iteration"></svg>
<p><small>Shown as P2 win rate minus 50 percentage points. Lower is better. Bars are approximate 95% intervals from game sampling; they do not measure responder-search error. This is one-sided and is not Nash exploitability.</small></p>
<table><thead><tr><th>CFR+</th><th>P1 win</th><th>95% interval</th><th>Games</th></tr></thead><tbody id="score-rows"></tbody></table></section>
<section class="card" style="margin-top:14px"><h2>Latest scored snapshot across meta iterations</h2>
<div class="sub" id="meta-state">Only meta iteration 1 exists so far.</div><svg id="meta-plot" viewBox="0 0 820 280" role="img" aria-label="Final depth-one exploitability by meta iteration"></svg></section>
<section class="card" style="margin-top:14px"><h2>Latest metrics</h2><pre id="metrics">No policy metrics yet.</pre></section>
<p><small>Refreshes every 10 seconds. The dashboard reads saved progress; it does not control the run.</small></p>
</main><script>
const get=id=>document.getElementById(id);
const pct=(a,b)=>b>0?Math.max(0,Math.min(100,100*a/b)):0;
const number=x=>Number(x||0).toLocaleString();
function setText(id,v){get(id).textContent=String(v)}
const SVG='http://www.w3.org/2000/svg';
function shape(parent,tag,attrs){const e=document.createElementNS(SVG,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));parent.appendChild(e);return e}
function label(parent,x,y,value,attrs={}){const e=shape(parent,'text',{x,y,fill:'#aebdc7','font-size':12,...attrs});e.textContent=value;return e}
function plot(id,points,mode){
 const svg=get(id);svg.replaceChildren();const final=mode==='meta';const H=final?280:320;
 const L=66,R=788,T=22,B=H-48;
 const refs=[{v:.5-.459225,name:'P22+B',color:'#c8a7ef'},
             {v:.5-.457154,name:'Pure B',color:'#e6b866'}];
 const all=[...points.flatMap(p=>p.d1_exploitability_ci95||[p.d1_discovered_exploitability]),...refs.map(r=>r.v)];
 const low=Math.max(0,Math.floor((Math.min(...all)-.003)*100)/100);
 const high=Math.ceil((Math.max(...all)+.003)*100)/100;
 const y=v=>B-(v-low)/(high-low)*(B-T);
 const maxMeta=final?Math.max(...points.map(p=>p.meta_iteration)):1;
 const maxCfr=final?1:Math.max(1000,...points.map(p=>p.cfr_iteration));
 const x=final?(v=>maxMeta===1?(L+R)/2:L+(v-1)/(maxMeta-1)*(R-L)):
               (v=>L+v/maxCfr*(R-L));
 for(let j=0;j<=4;j++){const v=low+(high-low)*j/4,yy=y(v);
   shape(svg,'line',{x1:L,y1:yy,x2:R,y2:yy,stroke:'#304550'});
   label(svg,L-8,yy+4,(100*v).toFixed(1)+'%',{'text-anchor':'end'});
 }
 const ticks=final?Array.from(new Set(points.map(p=>p.meta_iteration))):
   Array.from({length:6},(_,i)=>Math.round(i*maxCfr/5));
 for(const v of ticks){let xx=x(v);shape(svg,'line',{x1:xx,y1:B,x2:xx,y2:B+5,stroke:'#72858f'});
   label(svg,xx,B+21,v,{'text-anchor':'middle'});}
 label(svg,(L+R)/2,H-8,final?'Meta iteration':'CFR+ iteration',{'text-anchor':'middle'});
 for(const r of refs){const yy=y(r.v);shape(svg,'line',{x1:L,y1:yy,x2:R,y2:yy,stroke:r.color,'stroke-dasharray':'5 5','stroke-width':1.5});
   label(svg,R-6,yy-5,r.name,{fill:r.color,'text-anchor':'end'});}
 const sorted=[...points].sort((a,b)=>(final?a.meta_iteration-b.meta_iteration:a.cfr_iteration-b.cfr_iteration));
 if(sorted.length>1)shape(svg,'polyline',{points:sorted.map(p=>`${x(final?p.meta_iteration:p.cfr_iteration)},${y(p.d1_discovered_exploitability)}`).join(' '),
   fill:'none',stroke:'#5ad3af','stroke-width':2.5});
 for(const p of sorted){const xx=x(final?p.meta_iteration:p.cfr_iteration),ci=p.d1_exploitability_ci95||[p.d1_discovered_exploitability,p.d1_discovered_exploitability];
   shape(svg,'line',{x1:xx,y1:y(ci[0]),x2:xx,y2:y(ci[1]),stroke:'#5ad3af','stroke-width':1.5});
   for(const bound of ci)shape(svg,'line',{x1:xx-4,y1:y(bound),x2:xx+4,y2:y(bound),stroke:'#5ad3af','stroke-width':1.5});
   const dot=shape(svg,'circle',{cx:xx,cy:y(p.d1_discovered_exploitability),r:4.5,fill:'#5ad3af'});
   shape(dot,'title',{}).textContent=`Meta ${p.meta_iteration}, CFR+ ${p.cfr_iteration}: ${(100*p.d1_discovered_exploitability).toFixed(3)}% [${(100*ci[0]).toFixed(3)}, ${(100*ci[1]).toFixed(3)}], ${(p.replicates||0)*(p.games_per_replicate||0)} games`;
 }
}
async function refresh(){try{
 const response=await fetch('/state',{cache:'no-store'});if(!response.ok)throw new Error('HTTP '+response.status);
 const s=await response.json();setText('updated','Updated '+new Date().toLocaleTimeString());
 const t=s.table||{};let tc=Number(t.completed_histories||0),tt=Number(t.total_histories||52394);
 setText('table-count',number(tc)+' / '+number(tt));get('table-bar').style.width=pct(tc,tt)+'%';
 setText('table-state',t.status||'pending');
 setText('table-detail',t.reps?`${t.reps} rollouts per leaf · ${t.stage==='full_d1_column'?'full P2 depth-one responder':'B + J'} · latest claims ${Array.isArray(t.claims)?t.claims.join(' → '):'—'} · ${Math.round(t.elapsed_seconds||0)} s elapsed`:'Waiting for first checkpoint');
 const c=s.solve||{};let cc=Number(c.completed_roots||0),ct=Number(c.target_roots||0);
 setText('solve-count',ct?number(cc)+' / '+number(ct):'Pending');get('solve-bar').style.width=pct(cc,ct)+'%';
 setText('solve-state',c.status||'pending');setText('solve-detail',c.message||'Batched live-regret solver is being prepared');
 const e=s.eval||{};setText('eval-title',e.title||'Pending');setText('eval-state',e.status||'pending');
 setText('eval-detail',e.message||'Fixed-policy and fresh depth-one checks follow the solve');
 const tr=s.trend||{};let pts=tr.points||[];const sw=s.sweep||{};
 setText('sweep-state',sw.status==='running'?sw.message||'Evaluating snapshots':
   sw.status==='complete'?`All ${pts.length} snapshot scores complete`:
   pts.length?`${pts.length} saved snapshot score(s)`:'Waiting for snapshot scores');
 if(pts.length){const latestMeta=Math.max(...pts.map(p=>p.meta_iteration));
   const within=pts.filter(p=>p.meta_iteration===latestMeta).sort((a,b)=>a.cfr_iteration-b.cfr_iteration);
   plot('within-plot',within,'within');
   const body=get('score-rows');body.replaceChildren();
   for(const p of within){const row=document.createElement('tr');
     for(const value of [p.cfr_iteration,`${(100*p.p1_win).toFixed(3)}%`,
       `[${(100*p.p1_win_ci95[0]).toFixed(3)}, ${(100*p.p1_win_ci95[1]).toFixed(3)}]%`,
       number((p.replicates||0)*(p.games_per_replicate||0))]){
       const cell=document.createElement('td');cell.textContent=String(value);row.appendChild(cell)}
     body.appendChild(row)}
   const byMeta=new Map();for(const p of pts){const old=byMeta.get(p.meta_iteration);if(!old||p.cfr_iteration>old.cfr_iteration)byMeta.set(p.meta_iteration,p)}
   const meta=[...byMeta.values()];plot('meta-plot',meta,'meta');
   setText('meta-state',meta.length===1?'Only meta iteration 1 exists so far. Future meta iterations will add points.':`${meta.length} meta iterations scored`);
 }
 if(s.metrics){get('metrics').textContent=JSON.stringify(s.metrics,null,2)}
 }catch(err){setText('updated','Dashboard connection: '+err.message)}}
refresh();setInterval(refresh,10000);
</script></body></html>"""


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--solve-dir", type=Path,
                        help="Active CFR+ solve directory; defaults to run-root/solve")
    parser.add_argument("--table-dir", type=Path,
                        help="Active continuation table directory")
    parser.add_argument("--evaluation-dir", type=Path,
                        help="Active evaluation directory; defaults to run-root/evaluation")
    parser.add_argument("--port", type=int, default=18789)
    args = parser.parse_args()
    solve_dir = args.solve_dir or args.run_root / "solve"
    table_dir = args.table_dir or args.run_root / "leaf_table_bj_16"
    evaluation_dir = args.evaluation_dir or args.run_root / "evaluation"

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                payload = HTML.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif self.path == "/state":
                state = {
                    "time_utc": datetime.now(timezone.utc).isoformat(),
                    "table": read_json(table_dir / "progress.json"),
                    "solve": read_json(solve_dir / "progress.json"),
                    "eval": read_json(evaluation_dir / "progress.json"),
                    "metrics": read_json(evaluation_dir / "metrics.json"),
                    "sweep": read_json(args.run_root / "snapshot_sweep" / "progress.json"),
                    "trend": read_json(args.run_root / "snapshot_sweep" / "trend.json"),
                }
                payload = json.dumps(state).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *values):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Serving nested dashboard on 127.0.0.1:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
