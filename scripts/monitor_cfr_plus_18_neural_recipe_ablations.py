#!/usr/bin/env python3
"""Read-only dashboard for C/F/O/P neural CFR+ recipe ablations."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import shutil
import threading
import time
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARMS = ("C", "F", "O", "P")
COLORS = {"C": "#2563eb", "F": "#d97706", "O": "#059669", "P": "#9333ea"}
KINDS = (("o4", "-", 1.0), ("online", "--", 0.7), ("current", ":", 0.7))
PLOT_LOCK = threading.Lock()
FIRST_PLAYER_VALUE = 0.5373
PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>18-claim neural recipe</title>
<style>body{font:14px system-ui;color:#182132;background:#f4f6fa;max-width:1650px;margin:1.5rem auto;padding:0 1rem}
.card{background:white;padding:1rem;border-radius:10px;margin:1rem 0}img{width:100%}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.55rem;border-bottom:1px solid #e3e6eb}th{background:#f8fafc}small{color:#64748b}</style></head>
<body><h1>18-claim neural recipe ablations</h1><p id="status">Loading…</p>
<div class="card"><table><thead><tr><th>Arm</th><th>Status</th><th>Iteration</th><th>Training min</th><th>Roots P1/P2</th><th>O4 exact</th><th>Online exact</th><th>Current exact</th><th>Evaluations</th><th>Checkpoint GiB</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="card"><h2>Exact exploitability</h2><small>Solid: O4; dashed: online average; dotted: current regret-matched policy. Lower is better. The two seat contributions use first-player game value ≈0.5373.</small><img id="scores" src="/scores.png"></div>
<div class="card"><h2>Measured training cost</h2><small>Training minutes exclude O4 refits and exact evaluation. Counts are logged every iteration.</small><img id="cost" src="/cost.png"></div>
<script>function n(x,d=3){return x==null?'—':Number(x).toFixed(d)}async function refresh(){try{let r=await fetch('/api',{cache:'no-store'});if(!r.ok)throw Error(r.status);let s=await r.json();document.getElementById('status').textContent=`${s.updated} · ${s.active} active trainers · ${s.disk_free_gib.toFixed(1)} GiB disk free`;
document.getElementById('rows').innerHTML=s.arms.map(a=>`<tr><td>${a.arm}</td><td>${a.status}</td><td>${a.iteration??'—'}</td><td>${n(a.minute,1)}</td><td>${a.roots??'—'}</td><td>${n(a.o4,6)}</td><td>${n(a.online,6)}</td><td>${n(a.current,6)}</td><td>${a.evaluations}</td><td>${n(a.checkpoint_gib,2)}</td></tr>`).join('');let t=Date.now();document.getElementById('scores').src='/scores.png?t='+t;document.getElementById('cost').src='/cost.png?t='+t}catch(e){document.getElementById('status').textContent='Refresh failed: '+e}}refresh();setInterval(refresh,15000)</script></body></html>"""


def rows(path: Path) -> list[dict]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    result = []
    for line in lines:
        try:
            result.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return result


def snapshot(root: Path) -> dict:
    arms = []
    for arm in ARMS:
        run = root / arm
        training = rows(run / "training.jsonl")
        last = training[-1] if training else {}
        summary = {}
        try:
            summary = json.loads((run / "summary.json").read_text())
        except (OSError, json.JSONDecodeError):
            pass
        scores = {}
        count = 0
        for kind, _, _ in KINDS:
            evals = rows(run / f"evaluations_{kind}.jsonl")
            if evals:
                scores[kind] = evals[-1]["exploitability"]
                count += len(evals)
        ckpt = run / "latest_checkpoint.pt"
        age = time.time() - (run / "training.jsonl").stat().st_mtime if training else None
        status = summary.get("status") or ("running" if age is not None and age < 300
                       else "stalled" if training else "queued")
        arms.append({"arm": arm, "status": status,
                     "iteration": last.get("iteration", summary.get("iteration")),
                     "minute": last.get("measured_training_min", summary.get("measured_training_min")),
                     "roots": last.get("roots"), "o4": scores.get("o4"),
                     "online": scores.get("online"), "current": scores.get("current"),
                     "evaluations": count,
                     "checkpoint_gib": ckpt.stat().st_size / 1024**3 if ckpt.exists() else None})
    return {"arms": arms, "active": sum(a["status"] == "running" for a in arms),
            "disk_free_gib": shutil.disk_usage(root).free / 1024**3,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def figure(root: Path, kind: str) -> bytes:
    fig, axes = plt.subplots(1, 3 if kind == "scores" else 2,
                             figsize=(18 if kind == "scores" else 13, 5))
    if kind == "scores":
        for arm in ARMS:
            run = root / arm
            for policy_kind, style, opacity in KINDS:
                data = rows(run / f"evaluations_{policy_kind}.jsonl")
                if not data:
                    continue
                x = [r["iteration"] for r in data]
                offsets = ((0., 0.) if FIRST_PLAYER_VALUE is None else
                           (FIRST_PLAYER_VALUE, 1 - FIRST_PLAYER_VALUE))
                y = ([r["exploitability"] for r in data],
                     [r["p_first"] - offsets[0] for r in data],
                     [r["p_second"] - offsets[1] for r in data])
                for ax, values in zip(axes, y):
                    ax.plot(x, values, style, color=COLORS[arm], alpha=opacity,
                            label=f"{arm} {policy_kind}", marker="o", markersize=2)
        for ax, title in zip(axes, ("Total", "First-player contribution", "Second-player contribution")):
            ax.set(title=title, xlabel="CFR+ iteration", ylabel="Exact exploitability")
            ax.set_yscale("symlog", linthresh=0.0001)
        axes[0].set_yscale("log")
        if FIRST_PLAYER_VALUE is None:
            for ax, title in zip(axes[1:], ("BR as first player", "BR as second player")):
                ax.set(title=title, ylabel="Exact best-response win probability", yscale="linear")
    else:
        for arm in ARMS:
            data = rows(root / arm / "training.jsonl")
            if not data:
                continue
            x = [r["iteration"] for r in data]
            axes[0].plot(x, [r["measured_training_min"] for r in data],
                         color=COLORS[arm], label=arm)
            axes[1].plot(x, [r["iteration_s"] for r in data],
                         color=COLORS[arm], label=arm, alpha=.7)
        axes[0].set(xlabel="CFR+ iteration", ylabel="Measured training minutes")
        axes[1].set(xlabel="CFR+ iteration", ylabel="Seconds per iteration")
    for ax in axes:
        ax.grid(alpha=.25)
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        axes[-1].legend(handles, labels, fontsize=8, ncol=2)
    fig.tight_layout()
    output = BytesIO()
    fig.savefig(output, format="png", dpi=125)
    plt.close(fig)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8775)
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlparse(self.path).path
            if path == "/":
                body, mime = PAGE.encode(), "text/html; charset=utf-8"
            elif path == "/api":
                body, mime = json.dumps(snapshot(root)).encode(), "application/json"
            elif path in ("/scores.png", "/cost.png"):
                with PLOT_LOCK:
                    body = figure(root, path[1:-4])
                mime = "image/png"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"Ablation dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
