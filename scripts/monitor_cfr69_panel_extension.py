"""Read-only dashboard for the 100-to-200 first-response LP extension."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlparse


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>CFR-69 panel extension</title><style>
:root{font-family:system-ui,Segoe UI,sans-serif;color:#e9eef5;background:#101720}*{box-sizing:border-box}body{margin:0}main{max-width:1140px;margin:auto;padding:30px 18px}h1{margin:0 0 5px;font-size:28px}h2{font-size:17px;margin:0 0 12px}.muted{color:#a2b2c3}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0}.card,section{background:#1a2633;border:1px solid #324252;border-radius:12px;padding:16px}.label{color:#a2b2c3;font-size:12px;text-transform:uppercase;letter-spacing:.06em}.val{font-size:25px;font-weight:700;margin:5px 0}.bar{height:11px;background:#34465a;border-radius:8px;overflow:hidden;margin:13px 0}.fill{height:100%;background:#55bbab;width:0}.row{display:flex;justify-content:space-between;gap:20px;padding:7px 0;border-top:1px solid #304052}.row:first-child{border:0}section{margin:14px 0}table{width:100%;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #304052;text-align:left}th{color:#a2b2c3;font-weight:500}.bad{color:#ff827d}.good{color:#65d5ae}.hint{font-size:13px;line-height:1.5}code{overflow-wrap:anywhere}@media(max-width:760px){.grid{grid-template-columns:repeat(2,1fr)}table{font-size:12px}}</style></head><body><main>
<h1>69-claim: second 100 first-response roots</h1><div class="muted">P22 opening · saved 100-root LP retained · B/J/Call/first-only P2 menu at new roots · 5090 · updated <span id="updated">connecting</span></div>
<div class="grid"><div class="card"><div class="label">Run state</div><div class="val" id="stage">—</div><div class="muted" id="root">—</div></div><div class="card"><div class="label">New roots solved</div><div class="val" id="solved">—</div><div class="bar"><div class="fill" id="fill"></div></div></div><div class="card"><div class="label">Saved value columns</div><div class="val" id="columns">—</div><div class="muted">of 300 (B, J, first-only)</div></div><div class="card"><div class="label">Elapsed</div><div class="val" id="elapsed">—</div><div class="muted" id="option">—</div></div></div>
<section><h2>Whole-game P1 win rate</h2><table><thead><tr><th>Opponent</th><th>Existing 100 LP</th><th>Extended 200 LP</th><th>Paired gain</th></tr></thead><tbody id="scores"></tbody></table><p class="muted hint">Each depth-one result uses its own newly built P2 responder. These are sampled game scores, not exact exploitability. Fixed B and J are included because the depth-one responder can miss weaknesses.</p></section>
<section><h2>50/50 B/J range-objective re-solve</h2><div class="row"><span>Run state</span><strong id="rangeStage">waiting</strong></div><div class="row"><span>Roots solved</span><strong id="rangeRoots">0 / 200</strong></div><div class="row"><span>Latest policy change</span><strong id="rangeTv">—</strong></div><table><thead><tr><th>Opponent</th><th>Saved 200-root P1 win</th><th>Range-mix P1 win</th><th>Paired gain</th></tr></thead><tbody id="rangeScores"></tbody></table><p class="muted hint">The full-support guard is unchanged; only the objective weights over P2 hands use the 50/50 mixture of B- and J-conditioned raise ranges. This reuses saved leaf columns.</p></section>
<section><h2>Most recently solved roots</h2><table><thead><tr><th>Root</th><th>LP value gain over B at that root</th><th>Mean policy change from B</th><th>Root time</th></tr></thead><tbody id="roots"></tbody></table><p class="muted hint">The local LP value gain is estimated on its four-option payoff table; it is not a whole-game win-rate gain.</p></section>
<section><h2>Recent events</h2><div id="events" class="hint"></div></section><p class="muted hint">Saved artifacts: <code id="path"></code>. Dashboard reads run files only.</p></main><script>
const $=id=>document.getElementById(id),pc=x=>x==null?'—':(100*x).toFixed(3)+'%',fmt=x=>x==null?'—':Number(x).toFixed(3),tm=s=>s?new Date(s).toLocaleTimeString():'—';
function render(d){$('updated').textContent=new Date().toLocaleTimeString();$('stage').textContent=d.status.stage||'starting';$('stage').className='val '+(d.status.stage==='error'?'bad':d.status.stage==='complete'?'good':'');$('root').textContent=d.status.current_root?'root ('+d.status.current_root.join(', ')+')':'—';$('solved').textContent=d.roots.length+' / 100';$('fill').style.width=Math.min(d.roots.length,100)+'%';$('columns').textContent=d.columns+' / 300';$('option').textContent=d.status.option?'Collecting '+d.status.option:d.status.opponent?'Evaluating '+d.status.opponent+' · '+d.status.policy:'';let start=d.manifest.created_utc;let sec=start?(Date.now()-Date.parse(start))/1000:0;$('elapsed').textContent=start?Math.floor(sec/3600)+'h '+Math.floor(sec%3600/60)+'m':'—';$('path').textContent=d.path;
let s=d.evaluation||{};$('scores').innerHTML=['J','B','D1'].map(k=>{let v=s[k],p=v?.paired_p1_gain;return `<tr><td>${k}</td><td>${pc(v?.baseline_p1_win)}</td><td>${pc(v?.extended_p1_win)}</td><td>${p?((100*p.p1_win_gain).toFixed(3)+' pp ['+(100*p.approx_95_ci[0]).toFixed(3)+', '+(100*p.approx_95_ci[1]).toFixed(3)+']'):'—'}</td></tr>`}).join('');
$('roots').innerHTML=d.roots.slice(-12).reverse().map(x=>`<tr><td>(${x.root.join(', ')})</td><td>${fmt(x.entered_p1_LP-x.entered_p1_B)}</td><td>${pc(x.mean_tv_from_B)}</td><td>${Math.round(x.elapsed_seconds)} s</td></tr>`).join('')||'<tr><td colspan="4">Waiting for the first solve</td></tr>';
$('events').innerHTML=d.events.slice(-12).reverse().map(x=>`<div class="row"><span>${tm(x.utc)} · ${x.event}${x.root?' · ('+x.root.join(', ')+')':''}${x.option?' · '+x.option:''}</span><span>${x.error||''}</span></div>`).join('')||'Waiting for events';}
function renderRange(d){let s=d.range_mix||{};let st=s.status||{};$('rangeStage').textContent=st.stage||'waiting';$('rangeRoots').textContent=(st.completed||0)+' / 200'+(st.current_root?' · root ('+st.current_root.join(', ')+')':'');$('rangeTv').textContent=st.latest?.mean_tv_from_saved_policy==null?'—':(100*st.latest.mean_tv_from_saved_policy).toFixed(2)+'% row TV';let scores=s.scores||{};$('rangeScores').innerHTML=['J','B','D1'].map(k=>{let v=scores[k];let g=v?.paired_p1_gain;return `<tr><td>${k}</td><td>${pc(v?.baseline_p1_win)}</td><td>${pc(v?.range_mix_p1_win)}</td><td>${g?((100*g.p1_win_gain).toFixed(3)+' pp ['+(100*g.approx_95_ci[0]).toFixed(3)+', '+(100*g.approx_95_ci[1]).toFixed(3)+']'):'—'}</td></tr>`}).join('')}
async function tick(){try{let r=await fetch('/api/status',{cache:'no-store'});if(!r.ok)throw Error('HTTP '+r.status);let d=await r.json();render(d);renderRange(d)}catch(e){$('stage').textContent='disconnected';$('root').textContent=String(e)}}tick();setInterval(tick,10000);
</script></body></html>"""


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def snapshot(root: Path) -> dict:
    roots = []
    for path in root.glob("roots/*/summary.json"):
        row = read_json(path, None)
        if row is not None:
            roots.append(row)
    roots.sort(key=lambda row: row["root_index"])
    columns = sum(1 for _ in root.glob("roots/*/column_*.npy"))
    events = []
    try:
        for line in (root / "progress.jsonl").read_text(encoding="utf-8").splitlines()[-35:]:
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    except OSError:
        pass
    evaluation = read_json(root / "evaluation" / "summary.json", {})
    if not evaluation:
        for opponent in ("J", "B", "D1"):
            previous = read_json(root / "evaluation" / f"score_{opponent}_LP_100.json", None)
            extended = read_json(root / "evaluation" /
                                 f"score_{opponent}_LP_200_first_only.json", None)
            if previous or extended:
                evaluation[opponent] = {
                    "baseline_p1_win": 1 - previous["p2_win_probability"] if previous else None,
                    "extended_p1_win": 1 - extended["p2_win_probability"] if extended else None,
                }
    range_root = root.parent / "cfr69_range_mixture_guarded_20261021"
    range_status = read_json(range_root / "status.json", {})
    range_score = {}
    for opponent in ("J", "B", "D1"):
        score = read_json(range_root / "evaluation" / f"summary_{opponent}.json", None)
        if score:
            range_score[opponent] = score
    range_solved = sum(1 for _ in range_root.glob("roots/*/summary.json"))
    return {"manifest": read_json(root / "manifest.json", {}),
            "status": read_json(root / "status.json", {}),
            "roots": roots, "columns": columns,
            "evaluation": evaluation,
            "events": events, "path": str(root),
            "range_mix": {"status": range_status, "scores": range_score,
                          "roots_solved": range_solved,
                          "path": str(range_root)}}


class Handler(BaseHTTPRequestHandler):
    root = Path(".")

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/status":
            body = json.dumps(snapshot(self.root)).encode()
            content_type = "application/json"
        elif path == "/":
            body = PAGE.encode()
            content_type = "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18786)
    args = parser.parse_args()
    Handler.root = args.run_root.resolve()
    print(f"Dashboard at 127.0.0.1:{args.port} reading {Handler.root}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
