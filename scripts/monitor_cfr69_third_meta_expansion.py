"""Read-only dashboard for the four-round third-decision meta expansion."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path

HTML = """<!doctype html><html lang="en"><meta charset="utf-8">
<title>69-claim third-decision meta expansion</title>
<style>body{font:16px system-ui,sans-serif;background:#101923;color:#e9f2fa;max-width:1050px;margin:30px auto;padding:0 18px}
h1{font-size:27px}h2{font-size:18px;margin-top:28px}p{color:#a9bac9}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px}
.card{background:#1c2c3a;border-radius:10px;padding:15px}.label{color:#a6bacb;font-size:13px}.value{font-size:24px;font-weight:bold;margin-top:5px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;border-bottom:1px solid #314453;text-align:right}td:first-child,th:first-child{text-align:left}
.interval{display:block;font-size:12px;color:#a9bac9;white-space:nowrap}.muted{color:#9badba}a{color:#83d4e2}</style>
<h1>69-claim third-decision meta expansion</h1><p id="subtitle">Loading...</p>
<div id="cards" class="cards"></div>
<h2>Completed rounds</h2><p>Each round adds one full-game depth-one P2 option and processes new and saved roots. Higher P1 win is better. Brackets are approximate 95% sampling intervals; older fixed-opponent rounds use conservative intervals from their saved win rate and game count.</p>
<table><thead><tr><th>Round</th><th>New processed</th><th>Total processed</th><th>Saved roots</th><th>P1 vs B</th><th>P1 vs J</th><th>P1 vs fresh D1</th></tr></thead><tbody id="rounds"></tbody></table>
<h2>Recent roots in current round</h2><table><thead><tr><th>Public history</th><th>Type</th><th>Saved</th><th>Seconds</th><th>Held-out minimum guard</th></tr></thead><tbody id="recent"></tbody></table>
<p id="footer" class="muted"></p>
<script>
const pct=x=>Number.isFinite(x)?(100*x).toFixed(4)+'%':'—';
const num=(x,d=1)=>Number.isFinite(x)?x.toFixed(d):'—';
function fixedScore(x){if(!x)return '—';const p=x.sparse_p1_win,n=x.games;
 const ci=x.sparse_p1_win_ci95||(Number.isFinite(p)&&n>0?[
   p-1.96*Math.sqrt(p*(1-p)/n),p+1.96*Math.sqrt(p*(1-p)/n)]:null);
 return pct(p)+(ci?`<span class="interval">[${pct(ci[0])}, ${pct(ci[1])}]</span>`:'')}
function d1Score(x){if(!x)return '—';const raw=x.details?.p2_win_ci95;
 return pct(x.p1_win)+(raw?`<span class="interval">[${pct(1-raw[1])}, ${pct(1-raw[0])}]</span>`:'')}
async function update(){try{const r=await fetch('/api/status?'+Date.now());const d=await r.json();
 const o=d.outer||{},s=d.stage||{},rr=o.rounds||[],rows=s.roots||[];
 document.getElementById('subtitle').textContent=`${o.state||'starting'} · round ${o.current_round||1} of ${o.meta_iterations||4} · updated ${s.updated_utc||o.updated_utc||'—'}`;
 const cards=[['Round',`${o.current_round||1} / ${o.meta_iterations||4}`],['New roots',`${s.new_processed||0} / ${s.new_root_target||500}`],['All processed',`${s.processed||0} / ${s.total_target||'—'}`],['Saved roots',s.saved_roots??'—'],['Accepted this round',s.accepted||0],['Last root seconds',num(rows.at(-1)?.seconds)],['State',s.state||o.state||'—']];
 document.getElementById('cards').innerHTML=cards.map(([a,b])=>`<div class="card"><div class="label">${a}</div><div class="value">${b}</div></div>`).join('');
 document.getElementById('rounds').innerHTML=rr.map(x=>`<tr><td>${x.round}</td><td>${x.new_roots}</td><td>${x.processed}</td><td>${x.saved_roots}</td><td>${fixedScore(x.fixed?.B)}</td><td>${fixedScore(x.fixed?.J)}</td><td>${d1Score(x.fresh_d1)}</td></tr>`).join('')||'<tr><td colspan="7">First round is running.</td></tr>';
 document.getElementById('recent').innerHTML=rows.slice(-10).reverse().map(x=>`<tr><td>${(x.root||[]).join(' → ')}</td><td>${x.new?'new':'refresh'}</td><td>${x.accepted?'yes':'no'}</td><td>${num(x.seconds)}</td><td>${num(x.heldout?.min_p2_hand_guard_margin,4)}</td></tr>`).join('')||'<tr><td colspan="5">Waiting for first root.</td></tr>';
 document.getElementById('footer').textContent=`Snapshot: ${s.latest_snapshot||o.latest_snapshot||'pending'} · Menu: ${(s.menu||[]).join(', ')} · Scores compare complete policies with fixed opponents and separate fresh responders.`;
 }catch(e){document.getElementById('subtitle').textContent='Status unavailable: '+e}}
update();setInterval(update,10000);
</script></html>"""


def summary(root: Path) -> dict:
    outer_path = root / "progress.json"
    outer = json.loads(outer_path.read_text(encoding="utf-8")) if outer_path.exists() else {}
    number = outer.get("current_round", 1)
    stage_path = root / f"m{number:02d}" / "solve" / "status.json"
    stage = json.loads(stage_path.read_text(encoding="utf-8")) if stage_path.exists() else {}
    if stage:
        rows = stage.get("roots", [])
        stage["new_processed"] = sum(bool(row.get("new")) for row in rows)
        stage["new_root_target"] = len(stage.get("new_roots", []))
        stage["total_target"] = (len(stage.get("new_roots", [])) +
                                 len(stage.get("refreshed_roots", [])))
        stage["roots"] = rows[-10:]
        stage.pop("new_roots", None)
        stage.pop("refreshed_roots", None)
    return {"outer": outer, "stage": stage}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--port", type=int, default=18793)
    args = ap.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/api/status"):
                try:
                    data = summary(args.root)
                    body, code, mime = json.dumps(data).encode(), 200, "application/json"
                except Exception as error:
                    body, code, mime = json.dumps({"error": str(error)}).encode(), 500, "application/json"
            elif self.path in ("/", "/index.html"):
                body, code, mime = HTML.encode(), 200, "text/html; charset=utf-8"
            else:
                body, code, mime = b"Not found", 404, "text/plain"
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    print(f"Serving {args.root} on localhost:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
