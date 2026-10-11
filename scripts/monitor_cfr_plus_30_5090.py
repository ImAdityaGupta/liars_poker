#!/usr/bin/env python3
"""Dashboard for the 5090 trainer and the old VM's independent CPU BR queue."""

import argparse
from datetime import datetime, timezone
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import re
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FORK_NAME = "cfr30_5090_lr1e4_fork_0210_20261006"
SECOND_FORK_NAME = "cfr30_5090_lr5e5_fork_0960_20261007"


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path):
    try:
        with path.open(encoding="utf-8") as source:
            rows = []
            for line in source:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    continue
            return rows
    except OSError:
        return []


def evaluator_running():
    return subprocess.run(["tmux", "has-session", "-t", "cfr30_incoming_eval"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0


def evaluation_progress(eval_root, run_name):
    targets = sorted((eval_root / "shards").glob(f"{run_name}_*_average_policy"))
    if not targets:
        return "No O4 evaluation started"
    latest = targets[-1]
    summary_rows = read_json(eval_root / "summary.json", [])
    summary = next((row for row in summary_rows if row.get("id") == latest.name), {})
    target_shards = int(summary.get("target_shards", 60))
    progress = [read_json(path, {}) for path in latest.glob("*.progress.json")]
    done = [path for path in latest.glob("*.npz") if path.stem.isdigit()]
    done_shards = {int(path.stem) for path in done}
    games_done = sum(row.get("game_cases_completed", 0) for row in progress
                     if row.get("shard") not in done_shards)
    games_per_shard = next((2 * row["sweeps_total"] * row["hands_per_sweep"]
                            for row in progress if "sweeps_total" in row), 0)
    for path in done:
        with np.load(path, allow_pickle=False) as values:
            completed = 2 * len(values["seat0"]) * int(values["n_hands"])
        games_done += completed
        games_per_shard = games_per_shard or completed
    games_total = games_per_shard * target_shards
    active = "?"
    pool_status = ""
    try:
        lines = (eval_root / "queue.log").read_text(encoding="utf-8").splitlines()
        match = re.search(r"active=(\d+)", lines[-1]) if lines else None
        if match:
            active = match.group(1)
        gpu_match = re.search(r"gpu_active=(\d+)", lines[-1]) if lines else None
        cpu_match = re.search(r"cpu_active=(\d+)", lines[-1]) if lines else None
        if gpu_match and cpu_match:
            pool_status = f" ({gpu_match.group(1)} GPU + {cpu_match.group(1)} CPU)"
    except OSError:
        pass
    label = latest.name.rsplit("_", 2)[-2]
    if summary.get("extra_unbounded") and len(done) >= target_shards:
        return (f"{label}: {len(done)} shards complete (90 minimum); "
                f"{active} workers{pool_status}; {games_done:,} hand trajectories")
    if games_total:
        return (f"{label}: {len(done)}/{target_shards} shards complete; {active} workers{pool_status}; "
                f"{games_done:,}/{games_total:,} hand trajectories")
    return f"{label}: {len(done)}/{target_shards} shards complete; {active} workers{pool_status}"


def complete(rows, run_name):
    return [row for row in rows if row.get("arm") == run_name
            and row.get("completed_shards", 0) >= row.get("base_target_shards", row.get("target_shards"))]


def shard_count(row):
    if row.get("extra_unbounded"):
        return f"{row['completed_shards']} (90 minimum)"
    return f"{row['completed_shards']}/{row['target_shards']}"


def plot_positive_errorbars(axis, rows, *, color, label, linestyle="-"):
    usable = [row for row in rows if row.get("discovered_exploitability", 0) > 0]
    if not usable:
        return
    x = [int(row["snapshot"][:-1]) / 60 for row in usable]
    y = [row["discovered_exploitability"] for row in usable]
    half_width = [row.get("half_width_95", 0.0) for row in usable]
    lower = [min(error, max(value - 1e-8, 0.0)) for value, error in zip(y, half_width)]
    axis.errorbar(x, y, yerr=[lower, half_width], marker="o", capsize=3,
                  color=color, label=label, linestyle=linestyle)


def plot(run, eval_root, baseline_root):
    training = read_jsonl(run / "training.jsonl")
    fork_training = read_jsonl(run.parent / FORK_NAME / "training.jsonl")
    evaluations = complete(read_json(eval_root / "summary.json", []), run.name)
    fork_evaluations = complete(read_json(eval_root / "summary.json", []), FORK_NAME)
    second_training = read_jsonl(run.parent / SECOND_FORK_NAME / "training.jsonl")
    second_evaluations = complete(read_json(eval_root / "summary.json", []), SECOND_FORK_NAME)
    baseline_by_id = {row["id"]: row for row in
                      complete(read_json(baseline_root / "summary.json", []), "w2048")}
    baseline_by_id.update({row["id"]: row for row in
                           complete(read_json(eval_root / "summary.json", []), "w2048")})
    baseline = list(baseline_by_id.values())
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    if training:
        stride = max(1, len(training) // 600)
        sampled = training[::stride]
        minutes = [row["measured_training_min"] for row in sampled]
        axes[0, 0].plot(minutes, [row["iteration"] for row in sampled],
                        color="#0072b2", label="Original schedule")
        axes[0, 1].plot(minutes, [row["roots_by_player"][0] for row in sampled],
                        label="Original P1", color="#0072b2")
        axes[0, 1].plot(minutes, [row["roots_by_player"][1] for row in sampled],
                        label="Original P2", color="#d55e00")
        axes[1, 0].plot(minutes, [row["regret_learning_rate"] for row in sampled],
                        color="#009e73", label="Original schedule")
        axes[1, 0].set_yscale("log")
    if fork_training:
        stride = max(1, len(fork_training) // 600)
        sampled = fork_training[::stride]
        fork_minutes = [row["measured_training_min"] for row in sampled]
        axes[0, 0].plot(fork_minutes, [row["iteration"] for row in sampled],
                        color="#cc79a7", linestyle="--", label="Constant LR 1e-4 fork")
        axes[0, 1].plot(fork_minutes, [row["roots_by_player"][0] for row in sampled],
                        label="Fork P1", color="#0072b2", linestyle="--")
        axes[0, 1].plot(fork_minutes, [row["roots_by_player"][1] for row in sampled],
                        label="Fork P2", color="#d55e00", linestyle="--")
        axes[1, 0].plot(
            fork_minutes,
            [row["regret_learning_rate"] for row in sampled],
            color="#d55e00", linestyle="--", label="LR 1e-4 fork",
        )
        axes[1, 0].legend(fontsize=8)
    if second_training:
        sampled = second_training[::max(1, len(second_training) // 600)]
        minutes = [row["measured_training_min"] for row in sampled]
        axes[0, 0].plot(minutes, [row["iteration"] for row in sampled],
                        color="#9b4f00", linestyle=":", label="LR 5e-5 fork")
        axes[0, 1].plot(minutes, [row["roots_by_player"][0] for row in sampled],
                        color="#9b4f00", linestyle=":", label="Second fork P1")
        axes[0, 1].plot(minutes, [row["roots_by_player"][1] for row in sampled],
                        color="#8c564b", linestyle=":", label="Second fork P2")
        axes[1, 0].plot(minutes, [row["regret_learning_rate"] for row in sampled],
                        color="#9b4f00", linestyle=":", label="LR 5e-5 fork")
        axes[1, 0].legend(fontsize=8)
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    for kind, color in (("average_policy", "#0072b2"),
                        ("online_policy", "#009e73"), ("current_policy", "#d55e00")):
        selected = sorted((row for row in evaluations if row["kind"] == kind),
                          key=lambda row: row["snapshot"])
        plot_positive_errorbars(axes[1, 1], selected, color=color, label=kind)
    plot_positive_errorbars(
        axes[1, 1], sorted(fork_evaluations, key=lambda row: row["snapshot"]),
        color="#cc79a7", label="LR 1e-4 fork O4", linestyle="--",
    )
    plot_positive_errorbars(
        axes[1, 1], sorted(second_evaluations, key=lambda row: row["snapshot"]),
        color="#9b4f00", label="LR 5e-5 fork O4", linestyle=":",
    )
    old = sorted((row for row in baseline if row.get("kind") == "o4"),
                 key=lambda row: row["snapshot"])
    plot_positive_errorbars(axes[1, 1], old, color="#777777",
                            label="Previous W2048", linestyle="--")
    axes[0, 0].set(title="Training progress", xlabel="Measured training minutes", ylabel="Iteration")
    axes[0, 1].set(title="Roots per iteration", xlabel="Measured training minutes", ylabel="Roots")
    axes[1, 0].set(title="Regret learning rate", xlabel="Measured training minutes", ylabel="Learning rate")
    axes[1, 1].set(title="CPU depth-two BR (completed screens)", xlabel="Training hours",
                   ylabel="Discovered exploitability")
    axes[1, 1].set_yscale("log")
    axes[1, 1].legend(fontsize=8)
    for axis in axes.flat:
        axis.grid(alpha=0.22)
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=120)
    plt.close(fig)
    return output.getvalue()


def page(run, eval_root):
    status = read_json(run / "VM_STATUS.json", {})
    training = read_jsonl(run / "training.jsonl")
    fork_training = read_jsonl(run.parent / FORK_NAME / "training.jsonl")
    fork_status = read_json(run.parent / FORK_NAME / "VM_STATUS.json", {})
    last = training[-1] if training else {}
    fork_last = fork_training[-1] if fork_training else {}
    fork_last = fork_status.get("training_tail") or fork_last
    fork_checkpoint_gib = fork_status.get("rolling_checkpoint_gib")
    fork_checkpoint_text = (f"{fork_checkpoint_gib:.1f} GiB"
                            if fork_checkpoint_gib is not None else "not reported")
    fork_archives = fork_status.get("archived_checkpoint_count", "?")
    fork_heartbeat = "stale"
    try:
        fork_age = (datetime.now(timezone.utc) - datetime.fromisoformat(
            fork_status.get("updated_utc", ""))).total_seconds()
        fork_heartbeat = "live" if fork_age < 180 else "stale"
    except ValueError:
        pass
    all_rows = read_json(eval_root / "summary.json", [])
    rows = [row for row in all_rows if row.get("arm") == run.name]
    fork_rows = [row for row in all_rows if row.get("arm") == FORK_NAME]
    second_rows = [row for row in all_rows if row.get("arm") == SECOND_FORK_NAME]
    second_status = read_json(run.parent / SECOND_FORK_NAME / "VM_STATUS.json", {})
    second_training = read_jsonl(run.parent / SECOND_FORK_NAME / "training.jsonl")
    second_last = second_status.get("training_tail") or (second_training[-1] if second_training else {})
    historical_rows = [row for row in all_rows if row.get("arm") == "w2048"
                       and row.get("kind") == "o4"]
    gpu = status.get("gpu", {})
    updated = status.get("updated_utc", "never")
    try:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(updated)).total_seconds()
    except ValueError:
        age = float("inf")
    heartbeat = "fresh" if age < 180 else "stale"
    transferred = len(list((run / "snapshots").glob("*/TRANSFER_COMPLETE.json")))
    results = "".join(
        f"<tr><td>{escape(row['snapshot'])}</td><td>{escape(row['kind'])}</td>"
        f"<td>{row['discovered_exploitability']:.5f}</td>"
        f"<td>{row['half_width_95']:.5f}</td>"
        f"<td>{shard_count(row)}</td></tr>"
        for row in sorted(rows, key=lambda item: (item["snapshot"], item["kind"]))[-60:]
    )
    history_results = "".join(
        f"<tr><td>{escape(row['snapshot'])}</td><td>{row['discovered_exploitability']:.5f}</td>"
        f"<td>{row['half_width_95']:.5f}</td>"
        f"<td>{shard_count(row)}</td></tr>"
        for row in sorted(historical_rows, key=lambda item: int(item["snapshot"][:-1]), reverse=True)[:12]
    )
    fork_results = "".join(
        f"<tr><td>{escape(row['snapshot'])}</td><td>{row['discovered_exploitability']:.5f}</td>"
        f"<td>{row['half_width_95']:.5f}</td>"
        f"<td>{shard_count(row)}</td></tr>"
        for row in sorted(fork_rows, key=lambda item: item["snapshot"])
    )
    second_results = "".join(
        f"<tr><td>{escape(row['snapshot'])}</td><td>{row['discovered_exploitability']:.5f}</td>"
        f"<td>{row['half_width_95']:.5f}</td><td>{shard_count(row)}</td></tr>"
        for row in sorted(second_rows, key=lambda item: item["snapshot"])
    )
    text = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="60">
<title>30-claim RTX 5090 run</title><style>body{{font:15px system-ui,sans-serif;max-width:1500px;margin:1.5em auto;padding:0 1em;color:#183043;background:#f5f8fb}}
.card{{background:white;border:1px solid #dce3ec;border-radius:10px;padding:1em;margin:1em 0}}
.metrics{{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:1em}}
.metric{{background:#f4f7fa;padding:.8em;border-radius:8px}}b{{display:block;font-size:1.25em}}
img{{width:100%}}table{{border-collapse:collapse;width:100%}}td,th{{padding:.5em;text-align:left;border-bottom:1px solid #ddd}}
</style></head><body><h1>30-claim RTX 5090 training + old-VM BR</h1>
<p>Training and policy delivery run on the 5090. The independently pausable CPU evaluator runs on the old VM. BR values are discovered lower bounds, not exact exploitability.</p>
<div class="card metrics">
<div class="metric"><b>{last.get('measured_training_min', 0):.1f}m</b>Measured training</div>
<div class="metric"><b>{last.get('iteration', 0):,}</b>Iteration</div>
<div class="metric"><b>{fork_last.get('measured_training_min', 210):.1f}m</b>LR 1e-4 fork training</div>
<div class="metric"><b>{second_last.get('measured_training_min', 960):.1f}m</b>LR 5e-5 fork training</div>
<div class="metric"><b>{transferred}</b>Transferred snapshots</div>
<div class="metric"><b>{'running' if evaluator_running() else 'stopped'}</b>BR evaluator</div>
<div class="metric"><b>{gpu.get('utilization', '—')}%</b>5090 utilization</div>
<div class="metric"><b>{gpu.get('used_gib', 0):.1f} / {gpu.get('total_gib', 0):.1f} GiB</b>5090 VRAM</div>
<div class="metric"><b>{status.get('disk_free_gib', 0):.1f} GiB</b>5090 disk free</div>
<div class="metric"><b>{heartbeat}</b>Telemetry ({escape(updated)})</div></div>
<div class="card"><img src="/plot.png" alt="Training progress and BR estimates"></div>
<div class="card"><h2>LR 1e-4 fork progress</h2><div class="metrics">
<div class="metric"><b>{fork_last.get('measured_training_min', 210):.1f}m / 1350m</b>Fork training time (stopped)</div>
<div class="metric"><b>{fork_last.get('iteration', 21776):,}</b>Current iteration</div>
<div class="metric"><b>{fork_last.get('regret_learning_rate', 1e-4):.1e}</b>Regret fit LR</div>
<div class="metric"><b>{fork_checkpoint_text}</b>Latest rolling checkpoint</div>
<div class="metric"><b>{fork_archives}</b>Archived resumable checkpoints</div>
<div class="metric"><b>{fork_heartbeat}</b>Fork VM telemetry</div>
</div><p>Progress refreshes with the publisher's status sync (about once per minute). The 210m starting checkpoint is pinned separately.</p></div>
<div class="card"><h2>LR 5e-5 fork from 960m</h2><div class="metrics">
<div class="metric"><b>{second_last.get('measured_training_min', 960):.1f}m / 1620m</b>Measured training</div>
<div class="metric"><b>{second_last.get('iteration', 0):,}</b>Iteration</div>
<div class="metric"><b>{second_last.get('regret_learning_rate', 5e-5):.1e}</b>Regret fit LR</div>
</div><p>Continues the first fork's 960m checkpoint. O4 snapshots arrive every 30 measured training minutes.</p></div>
<div class="card"><h2>O4 CPU evaluation</h2><p>{escape(evaluation_progress(eval_root, run.name))}. Error bars show Monte Carlo uncertainty, not responder search error.</p>
<table><thead><tr><th>Snapshot</th><th>Policy</th><th>Estimate</th><th>±95%</th><th>Shards</th></tr></thead><tbody>{results}</tbody></table></div>
<div class="card"><h2>210m checkpoint fork: constant regret LR 1e-4</h2>
<p>The 240m scores compare both continuations from the saved 210m trainer state.</p>
<table><thead><tr><th>Snapshot</th><th>Estimate</th><th>±95%</th><th>Shards</th></tr></thead><tbody>{fork_results}</tbody></table></div>
<div class="card"><h2>960m checkpoint fork: constant regret LR 5e-5</h2>
<p>{escape(evaluation_progress(eval_root, SECOND_FORK_NAME))}</p>
<table><thead><tr><th>Snapshot</th><th>Estimate</th><th>95% half-width</th><th>Shards</th></tr></thead><tbody>{second_results}</tbody></table></div>
<div class="card"><h2>Earlier W2048 O4 snapshot re-evaluations</h2><p>Fallback queue runs newest historical snapshots first after current-run policies are caught up.</p>
<table><thead><tr><th>Snapshot</th><th>Estimate</th><th>±95%</th><th>Shards</th></tr></thead><tbody>{history_results}</tbody></table></div>
</body></html>"""
    return text.encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--inbox", type=Path, default=Path("/srv/liars_poker_eval_inbox"))
    parser.add_argument("--eval-root", type=Path, default=Path("/root/liars_poker/artifacts/cfr_plus_30_incoming_evaluations/precise_evaluations"))
    parser.add_argument("--baseline-root", type=Path, default=Path("/root/liars_poker/artifacts/cfr_plus_30_claim_first_run/main_20261003/precise_evaluations"))
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args()
    run = args.inbox / args.run_name

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?", 1)[0] == "/plot.png":
                body, kind = plot(run, args.eval_root, args.baseline_root), "image/png"
            else:
                body, kind = page(run, args.eval_root), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"30-claim dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
