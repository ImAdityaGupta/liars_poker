#!/usr/bin/env python3
"""Read-only live dashboard for the matched 30-claim sparse-selection run."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ARMS = ("sparse_uniform", "sparse_guided")
COLORS = {"sparse_uniform": "#2563a6", "sparse_guided": "#d06b23"}


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path, stride: int = 1) -> list[dict]:
    rows = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source):
                if line_number % stride:
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
    except OSError:
        pass
    return rows


def payload(root: Path) -> dict:
    evaluations = read_json(root / "precise_evaluations" / "summary.json", [])
    comparisons = read_json(root / "precise_evaluations" / "paired.json", [])
    arms = {}
    for name in ARMS:
        directory = root / name
        training = read_jsonl(directory / "training.jsonl", stride=20)
        latest = read_jsonl(directory / "training.jsonl")[-1:]
        if latest and (not training or training[-1].get("iteration") != latest[0].get("iteration")):
            training.extend(latest)
        checkpoint = directory / "latest_checkpoint.pt"
        arms[name] = {
            "summary": read_json(directory / "summary.json", {}),
            "training": training,
            "latest": latest[0] if latest else {},
            "q_fit": read_jsonl(directory / "q_fit.jsonl"),
            "risk_fit": read_jsonl(directory / "risk_fit.jsonl"),
            "snapshots": read_jsonl(directory / "snapshots.jsonl"),
            "checkpoint_gib": checkpoint.stat().st_size / 1024**3 if checkpoint.exists() else 0,
        }
    prefix = read_json(root / "prefix" / "summary.json", {})
    return {"prefix": prefix, "arms": arms, "evaluations": evaluations,
            "comparisons": comparisons}


def plot(data: dict) -> bytes:
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    for name, arm in data["arms"].items():
        rows = arm["training"]
        if not rows:
            continue
        minutes = [row["measured_training_min"] for row in rows]
        color = COLORS[name]
        axes[0, 0].plot(minutes, [row["iteration"] for row in rows],
                        color=color, label=name)
        axes[0, 1].plot(minutes,
                        [row.get("action_sampling", {}).get("claim_edge_fraction", math.nan)
                         for row in rows], color=color, label=name)
        fits = [row for row in arm["q_fit"] if isinstance(row.get("validation_mse"), (int, float))]
        if fits:
            axes[1, 0].plot([row.get("measured_training_min", 5.0) for row in fits],
                            [row["validation_mse"] for row in fits], color=color,
                            label=f"{name} Q")
        risks = [row for row in arm["risk_fit"]
                 if isinstance(row.get("validation_mse"), (int, float))]
        if risks:
            axes[1, 0].plot([row["measured_training_min"] for row in risks],
                            [row["validation_mse"] for row in risks], color=color,
                            linestyle="--", label=f"{name} risk")
    for name in ARMS:
        rows = sorted((row for row in data["evaluations"] if row.get("arm") == name
                       and isinstance(row.get("discovered_exploitability"), (int, float))),
                      key=lambda row: int(row["snapshot"][:-1]))
        if rows:
            axes[1, 1].errorbar([int(row["snapshot"][:-1]) for row in rows],
                                [row["discovered_exploitability"] for row in rows],
                                yerr=[row.get("half_width_95", 0) for row in rows],
                                color=COLORS[name], marker="o", capsize=3, label=name)
    axes[0, 0].set(xlabel="Measured training minutes", ylabel="Iteration", title="Training progress")
    axes[0, 1].set(xlabel="Measured training minutes", ylabel="Expanded / available claims",
                   title="Own-claim sampling")
    axes[1, 0].set(xlabel="Measured training minutes", ylabel="Held-out MSE",
                   title="Q and squared-residual fit")
    axes[1, 1].set(xlabel="Measured training minutes", ylabel="Depth-two discovered exploitability",
                   title="O4 average policy (paired shards)")
    scores = [row["discovered_exploitability"] for row in data["evaluations"]
              if isinstance(row.get("discovered_exploitability"), (int, float))]
    if scores and all(score > 0 for score in scores):
        axes[1, 1].set_yscale("log")
    for axis in axes.flat:
        axis.grid(alpha=0.25)
        if axis.lines:
            axis.legend(fontsize=8)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=120)
    plt.close(figure)
    return output.getvalue()


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>30-claim sparse selection</title>
<style>body{font:15px system-ui;background:#f4f7fb;color:#172b3a;max-width:1450px;margin:20px auto;padding:0 16px}
.card{background:white;border:1px solid #dce5ed;border-radius:10px;padding:18px;margin:14px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:left;border-bottom:1px solid #e5eaf0}
img{width:100%;height:auto}small{color:#536578}</style></head><body>
<h1>30 claims · sparse own-edge selection</h1>
<p>Same five-minute prefix and full/4/2 budget; blue samples optional claims uniformly, orange uses a risk/frontier mixture.</p>
<div class="card"><h2>Training</h2><div id="training">Loading…</div></div>
<div class="card"><h2>Curves</h2><small>Training arms run sequentially on one GPU. Evaluations begin only after both arms finish. Error bars cover Monte Carlo score uncertainty, not responder weakness.</small><img id="plot" alt="Experiment curves"></div>
<div class="card"><h2>Depth-two evaluation</h2><div id="evaluation">Pending</div></div>
<small id="updated"></small>
<script>
const format=(x,n=2)=>typeof x==='number'&&Number.isFinite(x)?x.toFixed(n):'—';
async function refresh(){try{
 const response=await fetch('/data.json',{cache:'no-store'});const data=await response.json();
 const cells=Object.entries(data.arms).map(([name,arm])=>{const last=arm.latest||{};const summary=arm.summary||{};
  return `<tr><td>${name}</td><td>${summary.status||'waiting'}</td><td>${format(last.measured_training_min??(summary.measured_training_s||0)/60,1)}</td><td>${last.iteration??summary.iteration??0}</td><td>${format(last.action_sampling?.claim_edge_fraction,3)}</td><td>${last.q_ready?'yes':'no'}</td><td>${last.risk_ready?'yes':'no'}</td><td>${arm.snapshots.length}</td><td>${format(arm.checkpoint_gib,2)}</td></tr>`;});
 document.getElementById('training').innerHTML=`<table><tr><th>Arm</th><th>State</th><th>Minutes</th><th>Iteration</th><th>Claim fraction</th><th>Q ready</th><th>Risk ready</th><th>Snapshots</th><th>Checkpoint GiB</th></tr>${cells.join('')}</table>`;
 const rows=[...data.evaluations].sort((a,b)=>Number(a.snapshot.slice(0,-1))-Number(b.snapshot.slice(0,-1)));
 document.getElementById('evaluation').innerHTML=rows.length?`<table><tr><th>Arm</th><th>Snapshot</th><th>Score</th><th>95% half-width</th><th>Shards</th></tr>${rows.map(row=>`<tr><td>${row.arm}</td><td>${row.snapshot}</td><td>${format(row.discovered_exploitability,5)}</td><td>${format(row.half_width_95,5)}</td><td>${row.completed_shards}/${row.target_shards}</td></tr>`).join('')}</table>`:'Waiting for both training arms to finish.';
 const comparisons=data.comparisons||[];
 if(comparisons.length){document.getElementById('evaluation').innerHTML+=`<p><b>Guided − uniform (paired, lower is better)</b></p><table><tr><th>Snapshot</th><th>Difference</th><th>95% interval</th><th>Paired sweeps</th></tr>${comparisons.map(row=>`<tr><td>${row.left.split('_').at(-2)}</td><td>${format(row.difference_left_minus_right,5)}</td><td>[${format(row.ci95[0],5)}, ${format(row.ci95[1],5)}]</td><td>${row.paired_sweeps}</td></tr>`).join('')}</table>`;}
 const next=new Image();next.onload=()=>{document.getElementById('plot').src=next.src;};next.src='/plot.png?t='+Date.now();
 document.getElementById('updated').textContent='Updated '+new Date().toLocaleTimeString();
 }catch(error){document.getElementById('updated').textContent='Refresh failed: '+error;}}
refresh();setInterval(refresh,20000);
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18780)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route not in {"/", "/data.json", "/plot.png"}:
                self.send_error(404)
                return
            data = payload(args.run_dir) if route != "/" else None
            if route == "/data.json":
                body, kind = json.dumps(data, allow_nan=False).encode(), "application/json"
            elif route == "/plot.png":
                body, kind = plot(data), "image/png"
            else:
                body, kind = HTML.encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"Dashboard listening on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
