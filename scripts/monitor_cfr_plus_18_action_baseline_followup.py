#!/usr/bin/env python3
"""Local dashboard for the 18-claim action-expansion follow-up on two VMs."""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import subprocess
import threading
import time
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REMOTE_READER = r"""
import json
from pathlib import Path

root = Path('/root/liars_poker/artifacts/cfr_plus_18_action_baseline_followup')
result = {}
for arm in ('none', 'B', 'D', 'control_resume', 'learned'):
    directory = root / arm
    training = []
    path = directory / 'training.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                training.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    evaluations = []
    for path in sorted(directory.glob('snapshots/*/COMPLETE.json')):
        try:
            evaluations.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError):
            pass
    summary = {}
    path = directory / 'summary.json'
    if path.exists():
        try:
            summary = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            pass
    log = root / (arm + '.log')
    result[arm] = {
        'training': training, 'evaluations': evaluations, 'summary': summary,
        'log_tail': log.read_text(errors='replace').splitlines()[-1] if log.exists() else '',
        'updated': path.stat().st_mtime if path.exists() else (
            (directory / 'training.jsonl').stat().st_mtime if (directory / 'training.jsonl').exists() else None),
    }
print(json.dumps(result))
"""

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>18-claim action expansion</title>
<style>body{font:14px system-ui;color:#182132;background:#f4f6fa;max-width:1400px;margin:24px auto;padding:0 16px}
.card{background:white;padding:16px;border-radius:10px;margin:16px 0}img{width:100%}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:8px;border-bottom:1px solid #e3e6eb}
th{background:#f8fafc}small{color:#64748b}</style></head><body>
<h1>18-claim action expansion</h1><p id="status">Loading…</p>
<div class="card"><table><thead><tr><th>Arm</th><th>Status</th><th>Iteration</th><th>Training min</th><th>Exact average</th><th>Exact current</th><th>Evaluations</th><th>Latest log</th></tr></thead><tbody id="rows"></tbody></table></div>
<div class="card"><h2>Exact exploitability</h2><small>Solid = O4-refitted average; dashed = current. Log vertical axis. Training minutes exclude refitting and evaluation.</small><img id="scores" src="/scores.png"></div>
<div class="card"><h2>Training throughput</h2><img id="throughput" src="/throughput.png"></div>
<script>function fmt(value,d=4){return value==null?'—':Number(value).toFixed(d)}
async function refresh(){try{const response=await fetch('/api',{cache:'no-store'});const data=await response.json();
document.getElementById('status').textContent=`Updated ${data.updated} · ${data.errors.length?data.errors.join('; '):'both VMs reachable'}`;
document.getElementById('rows').innerHTML=data.arms.map(a=>`<tr><td>${a.arm}</td><td>${a.status}</td><td>${a.iteration??'—'}</td><td>${fmt(a.minute,1)}</td><td>${fmt(a.average)}</td><td>${fmt(a.current)}</td><td>${a.evaluations}</td><td>${a.log_tail}</td></tr>`).join('');
const stamp=Date.now();for(const name of ['scores','throughput'])document.getElementById(name).src=`/${name}.png?t=${stamp}`;
}catch(error){document.getElementById('status').textContent=`Refresh failed: ${error}`}}
refresh();setInterval(refresh,20000)</script></body></html>"""

COLORS = {"full": "#555555", "none": "#2878b5", "none_followup": "#45a7d8",
          "call": "#d17821",
          "B": "#8e61a6", "D": "#399765", "control_resume": "#a65a36",
          "learned": "#db4190"}
LABELS = {"full": "A full", "none": "C cap 4", "none_followup": "C rerun",
          "call": "C call",
          "B": "B full + opponent split", "D": "D cap 4 + opponent split",
          "control_resume": "C continuation", "learned": "C + learned baseline"}


def local_arm(directory: Path, *, reference: bool = False) -> dict:
    training_path = directory / "training.jsonl"
    training = []
    if training_path.exists():
        for line in training_path.read_text(encoding="utf-8").splitlines():
            try:
                training.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    evaluations = []
    for path in sorted(directory.glob("snapshots/*/COMPLETE.json")):
        try:
            evaluations.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            pass
    summary_path = directory / "summary.json"
    summary = (json.loads(summary_path.read_text(encoding="utf-8"))
               if summary_path.exists() else {})
    if reference:
        summary["status"] = "reference"
    return {"training": training, "evaluations": evaluations,
            "summary": summary, "log_tail": ""}


def fetch(host: str, port: int, key: Path) -> dict:
    result = subprocess.run(
        ["ssh", "-q", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
         "-i", str(key), "-p", str(port), f"root@{host}", "/venv/main/bin/python -"],
        input=REMOTE_READER, text=True, capture_output=True, timeout=20,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip()[-250:] or f"ssh exit {result.returncode}")
    return json.loads(result.stdout)


def build_state(pilot: Path, followup: Path, remote: dict, errors: list[str]) -> dict:
    data = {arm: local_arm(pilot / arm, reference=True)
            for arm in ("full", "none", "call")}
    data.update({arm: local_arm(followup / arm) for arm in ("B", "D")
                 if (followup / arm / "training.jsonl").exists()})
    data.update({"none_followup" if arm == "none" else arm: local_arm(followup / arm)
                 for arm in ("none", "control_resume", "learned")
                 if (followup / arm / "training.jsonl").exists()})
    data.update(remote)
    arms = []
    for arm, item in data.items():
        training = item["training"]
        evaluations = item["evaluations"]
        last = training[-1] if training else {}
        latest = evaluations[-1] if evaluations else {}
        summary = item["summary"]
        arms.append({"arm": LABELS[arm], "key": arm,
                     "status": summary.get("status") or ("training" if training else "queued"),
                     "iteration": last.get("iteration", summary.get("iteration")),
                     "minute": last.get("measured_training_min", summary.get("measured_training_min")),
                     "average": latest.get("scores", {}).get("average_refit", {}).get("exploitability"),
                     "current": latest.get("scores", {}).get("current", {}).get("exploitability"),
                     "evaluations": len(evaluations), "log_tail": item["log_tail"]})
    return {"arms": arms, "series": data, "errors": errors,
            "updated": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())}


def plot(state: dict, kind: str) -> bytes:
    fig, axis = plt.subplots(figsize=(11, 4.6), constrained_layout=True)
    for arm, item in state["series"].items():
        color = COLORS[arm]
        if kind == "scores":
            for policy, style in (("average_refit", "-"), ("current", "--")):
                rows = item["evaluations"]
                if rows:
                    axis.plot([row["measured_training_min"] for row in rows],
                              [row["scores"][policy]["exploitability"] for row in rows],
                              style, marker="o", markersize=4, color=color,
                              alpha=1 if policy == "average_refit" else 0.45,
                              label=f"{LABELS[arm]} {policy.replace('_refit', '')}")
        elif item["training"]:
            axis.plot([row["measured_training_min"] for row in item["training"]],
                      [row["iteration"] for row in item["training"]],
                      color=color, label=LABELS[arm])
    if kind == "scores":
        axis.set_yscale("log")
        axis.set_ylabel("Exact exploitability")
    else:
        axis.set_ylabel("CFR+ iteration")
    axis.set_xlabel("Measured training minutes")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=135)
    plt.close(fig)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path,
                        default=Path("docs/data/cfr_plus_18_action_baseline_pilot_20261008"))
    parser.add_argument("--followup-dir", type=Path,
                        default=Path("artifacts/cfr_plus_18_action_baseline_followup"))
    parser.add_argument("--key", type=Path, default=Path.home() / ".ssh" / "arena_key")
    parser.add_argument("--port", type=int, default=18776)
    args = parser.parse_args()
    state = build_state(args.pilot_dir, args.followup_dir, {}, ["Waiting for first VM poll"])
    lock = threading.Lock()

    def poll() -> None:
        nonlocal state
        while True:
            remote = {}
            errors = []
            for host, port, arms in (("ssh1.vast.ai", 11772, ("none", "control_resume", "learned")),
                                     ("ssh7.vast.ai", 11142, ("B", "D"))):
                if arms == ("none", "control_resume", "learned") and all(
                    (args.followup_dir / arm / "summary.json").exists() for arm in arms
                ):
                    continue
                if arms == ("B", "D") and all(
                    (args.followup_dir / arm / "summary.json").exists() for arm in arms
                ):
                    continue
                try:
                    latest = fetch(host, port, args.key)
                    remote.update({"none_followup" if arm == "none" else arm: latest[arm]
                                   for arm in arms})
                except (OSError, ValueError, subprocess.SubprocessError) as error:
                    errors.append(f"{host}: {error}")
            with lock:
                state = build_state(args.pilot_dir, args.followup_dir, remote, errors)
            time.sleep(15)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            with lock:
                current = state
            path = urlparse(self.path).path
            if path == "/":
                body, mime = PAGE.encode(), "text/html; charset=utf-8"
            elif path == "/api":
                body, mime = json.dumps({key: value for key, value in current.items()
                                         if key != "series"}).encode(), "application/json"
            elif path in ("/scores.png", "/throughput.png"):
                body, mime = plot(current, path[1:-4]), "image/png"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    threading.Thread(target=poll, daemon=True).start()
    print(f"Dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
