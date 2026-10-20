#!/usr/bin/env python3
"""Read-only, in-place dashboard for full-expansion recursive Q."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from urllib.parse import urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.monitor_cfr_plus_30_action_value_fork import read_json, read_jsonl, reference_trajectory
from scripts.plot_cfr_plus_30_q_baselines import RECURSIVE


def last_jsonl(path: Path) -> list[dict]:
    try:
        with path.open("rb") as source:
            source.seek(0, 2)
            source.seek(max(0, source.tell() - 16_384))
            lines = source.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            try:
                return [json.loads(line)]
            except ValueError:
                continue
    except OSError:
        pass
    return []


def snapshot_roots(training_path: Path, snapshots: list[dict]) -> dict[int, int]:
    wanted = {row["iteration"] for row in snapshots}
    roots = {}
    if not wanted:
        return roots
    try:
        with training_path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                iteration = row.get("iteration")
                if iteration in wanted and "cumulative_roots" in row:
                    roots[iteration] = sum(row["cumulative_roots"])
                    if len(roots) == len(wanted):
                        break
    except OSError:
        pass
    return roots


def payload(inbox: Path, evaluation_root: Path, reference_root: Path, run_name: str) -> dict:
    run = inbox / run_name
    evaluations = read_json(evaluation_root / "precise_evaluations" / "summary.json", [])
    snapshots = read_jsonl(run / "snapshots.jsonl")
    roots = snapshot_roots(run / "training.jsonl", snapshots)
    reference_roots = read_json(reference_root / "5090_snapshot_roots.json", {})
    reference = reference_trajectory(reference_root)
    for row in reference:
        row["cumulative_roots"] = reference_roots.get(row["arm"], {}).get(row["snapshot"])
    return {
        "run_name": run_name,
        "summary": read_json(run / "summary.json", {}),
        "status": read_json(run / "VM_STATUS.json", {}),
        "training": last_jsonl(run / "training.jsonl"),
        "snapshots": [{**row, "cumulative_roots": roots.get(row["iteration"])}
                      for row in snapshots],
        "q_fit": read_jsonl(run / "q_fit.jsonl"),
        "evaluations": [row for row in evaluations if row.get("arm") == run_name],
        "reference": reference,
    }


def plot(data: dict) -> bytes:
    figure, axes = plt.subplot_mosaic(
        [["minutes", "iterations"], ["roots", "roots"], ["progress", "q"]],
        figsize=(13, 11), layout="constrained",
        gridspec_kw={"height_ratios": [1, 1.1, .9]},
    )
    snapshots = {row["snapshot"]: row for row in data["snapshots"]}
    evaluated = [(row, snapshots[row["snapshot"]]) for row in data["evaluations"]
                 if row.get("snapshot") in snapshots
                 and isinstance(row.get("discovered_exploitability"), (float, int))
                 and math.isfinite(row["discovered_exploitability"])
                 and isinstance(row.get("half_width_95"), (float, int))
                 and math.isfinite(row["half_width_95"])]
    evaluated.sort(key=lambda pair: pair[1]["iteration"])
    for axis, field, title in ((axes["minutes"], "measured_training_min", "Measured training minutes"),
                               (axes["iterations"], "iteration", "CFR+ iterations"),
                               (axes["roots"], "cumulative_roots", "Cumulative roots, both players")):
        reference = [row for row in data["reference"] if field in row
                     and isinstance(row[field], (float, int)) and row[field] > 0
                     and math.isfinite(row.get("discovered_exploitability", float("nan")))]
        if reference:
            axis.errorbar([row[field] for row in reference],
                          [row["discovered_exploitability"] for row in reference],
                          yerr=[row["half_width_95"] for row in reference],
                          label="Historical best: full expansion", color="#7450a7",
                          capsize=2, marker="s", markersize=3)
        if field == "measured_training_min":
            axis.errorbar(RECURSIVE[:, 0], RECURSIVE[:, 1], yerr=RECURSIVE[:, 2],
                          label="Historical recursive Q: capped 30/12/6", color="#d97706",
                          capsize=2, marker="^", markersize=3)
        elif field == "iteration":
            axis.errorbar([47_616], [0.0196272765], yerr=[0.0031057551],
                          label="Capped recursive Q: 540m endpoint", color="#d97706",
                          capsize=3, marker="^", markersize=6)
        points = [(row, snap) for row, snap in evaluated
                  if isinstance(snap.get(field), (float, int)) and snap[field] > 0]
        if points:
            axis.errorbar([snap[field] for _, snap in points],
                          [row["discovered_exploitability"] for row, _ in points],
                          yerr=[row["half_width_95"] for row, _ in points],
                          label="New: full expansion + recursive Q", color="#087f8c",
                          capsize=3, marker="o")
        axis.set(xlabel=title, ylabel="Depth-2 discovered exploitability", yscale="log")
        if field == "cumulative_roots":
            axis.set_xscale("log")
            axis.set_title("Quality per sampled root (not equal compute)")
        axis.grid(alpha=.25)
        axis.legend(fontsize=8)
    progress = [*data["snapshots"], *data["training"]]
    progress.sort(key=lambda row: row["measured_training_min"])
    if progress:
        axes["progress"].plot([row["measured_training_min"] for row in progress],
                        [row["iteration"] for row in progress], color="#087f8c", marker="o")
    axes["progress"].set(xlabel="Measured training minutes", ylabel="CFR+ iteration",
                   title="Training progress")
    axes["progress"].grid(alpha=.25)
    fits = [row for row in data["q_fit"] if "validation_mse" in row]
    if fits:
        minutes = [row.get("measured_training_min", 5) for row in fits]
        axes["q"].plot(minutes, [row["validation_mse"] for row in fits],
                        label="Q held-out MSE", color="#087f8c")
        axes["q"].plot(minutes, [row["zero_validation_mse"] for row in fits],
                        label="Zero predictor", color="#d97706", linestyle="--")
    axes["q"].set(xlabel="Measured training minutes", ylabel="Mean squared error",
                   title="Q prediction check")
    axes["q"].grid(alpha=.25)
    if fits:
        axes["q"].legend(fontsize=8)
    output = BytesIO()
    figure.savefig(output, format="png", dpi=135)
    plt.close(figure)
    return output.getvalue()


HTML = """<!doctype html><html><head><meta charset="utf-8"><title>30-claim full recursive Q</title>
<style>body{font:15px system-ui;background:#f4f7fa;color:#1a2938;max-width:1450px;margin:20px auto;padding:0 18px}
.card{background:#fff;border:1px solid #dce5ed;border-radius:10px;padding:18px;margin:15px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:8px;text-align:left;border-bottom:1px solid #e4eaf0}
img{width:100%;aspect-ratio:13/11;object-fit:contain}small{color:#506070}</style></head><body>
<h1>30 claims · full expansion + recursive Q</h1><p>One sampled opponent reply; Q corrects its backup. The archived curves are contextual, not matched controls.</p>
<div class="card"><h2>Training</h2><div id="training">Waiting for telemetry…</div></div>
<div class="card"><h2>Depth-two comparisons</h2><small>Logarithmic score axis; cumulative roots also use a logarithmic x-axis. Root counts sum both players. Error bars cover Monte Carlo scoring only, not the gap to exact BR. The capped-Q reference is omitted from the root plot because matching root counts are unavailable.</small><img id="plot" alt="Policy scores over training time, iterations, and cumulative roots"></div>
<div class="card"><h2>Snapshots and evaluator queue</h2><div id="evaluations">Waiting for evaluations…</div></div>
<div class="card"><h2>Q fit</h2><div id="qfit">Waiting for Q fits…</div></div>
<small id="updated"></small>
<script>
const fmt = (value, digits=2) => typeof value === 'number' && Number.isFinite(value) ? value.toFixed(digits) : '—';
const cell = value => `<td>${value}</td>`;
async function refresh() {
  try {
    const response = await fetch('/data.json', {cache:'no-store'});
    const data = await response.json();
    const last = data.training.at(-1) || {};
    const summary = data.summary || {};
    const status = data.status || {};
    document.getElementById('training').innerHTML = `<table><tr><th>State</th><th>Minutes / 1200</th><th>Iteration</th><th>Regret LR</th><th>Q active</th><th>Snapshots</th><th>Trainer disk free</th><th>GPU</th></tr><tr>${cell(summary.status || 'queued')}${cell(fmt(last.measured_training_min || (summary.measured_training_s || 0)/60,1))}${cell(last.iteration ?? summary.iteration ?? 0)}${cell(fmt(last.regret_learning_rate,6))}${cell(last.q_ready ? 'yes':'no')}${cell(data.snapshots.length)}${cell(fmt(status.disk_free_gib,1)+' GiB')}${cell(status.gpu?.name || '—')}</tr></table>`;
    const rows = [...data.evaluations].sort((a,b)=>Number(b.snapshot.slice(0,-1))-Number(a.snapshot.slice(0,-1)));
    document.getElementById('evaluations').innerHTML = `<table><tr><th>Snapshot</th><th>Estimate</th><th>95% half-width</th><th>Shards</th></tr>${rows.map(row=>`<tr>${cell(row.snapshot)}${cell(fmt(row.discovered_exploitability,5))}${cell(fmt(row.half_width_95,5))}${cell((row.completed_shards ?? 0)+'/'+(row.target_shards ?? 90))}</tr>`).join('')}</table>`;
    const fit = data.q_fit.at(-1) || {};
    document.getElementById('qfit').textContent = `Latest fit: ${fmt(fit.measured_training_min,1)} min · held-out MSE ${fmt(fit.validation_mse,5)} · zero baseline ${fmt(fit.zero_validation_mse,5)} · fit time ${fmt(fit.fit_s,2)} s`;
    document.getElementById('updated').textContent = 'Updated '+new Date().toLocaleTimeString();
    const next = new Image();
    next.onload = () => { document.getElementById('plot').src = next.src; };
    next.src = '/plot.png?t='+Date.now();
  } catch (error) { document.getElementById('updated').textContent = 'Refresh failed: '+error; }
}
refresh(); setInterval(refresh, 30000);
</script></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--port", type=int, default=8779)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            route = urlsplit(self.path).path
            if route not in {"/", "/data.json", "/plot.png"}:
                self.send_error(404)
                return
            data = payload(args.inbox, args.evaluation_root, args.reference_root, args.run_name)
            if route == "/data.json":
                body, content_type = json.dumps(data, allow_nan=False).encode(), "application/json"
            elif route == "/plot.png":
                body, content_type = plot(data), "image/png"
            else:
                body, content_type = HTML.encode(), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"Dashboard listening on 127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
