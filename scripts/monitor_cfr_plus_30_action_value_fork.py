#!/usr/bin/env python3
"""Read-only dashboard for the 30-claim action-value comparisons."""

from __future__ import annotations

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import math
from pathlib import Path
import sys
from urllib.parse import parse_qs, urlsplit

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.summarize_cfr_plus_30_action_value_fork import paired_difference


EXPERIMENTS = {
    "decision": {
        "title": "30 claims: decision-aware risk allocation",
        "description": "Matched continuation from the paused risk-Q checkpoint; the treatment reduces optional claim expansion only when Q is confidently below the best action.",
        "labels": {"risk_control": "Residual-risk control", "risk_decision": "Decision-aware gate"},
        "colors": {"risk_control": "#1769aa", "risk_decision": "#c05621"},
        "comparison": ("risk_decision", "risk_control"),
        "minutes": (630, 660, 690, 720),
    },
    "risk": {
        "title": "30 claims: risk-guided expansion versus recursive Q",
        "description": "Same five-minute prefix and Q width 256; risk guidance changes only the sampled traverser claims.",
        "labels": {"recursive": "Recursive Q 256", "cfr30_risk_guided_20261011": "Risk-guided Q 256"},
        "colors": {"recursive": "#1769aa", "cfr30_risk_guided_20261011": "#c05621"},
        "comparison": ("cfr30_risk_guided_20261011", "recursive"),
        "minutes": (30, 60, 90, 120, 180, 240, 300, 360, 420, 480, 540),
    },
    "opponent": {
        "title": "30 claims: one versus two opponent replies",
        "description": "Matched risk-guided Q256 fork; treatment samples two distinct opponent replies by policy-weighted inclusion, with recursive-Q correction.",
        "labels": {
            "cfr30_risk_guided_20261011": "One opponent reply",
            "cfr30_risk_opponent_two_20261011": "Two policy-weighted replies",
        },
        "colors": {
            "cfr30_risk_guided_20261011": "#1769aa",
            "cfr30_risk_opponent_two_20261011": "#c05621",
        },
        "comparison": ("cfr30_risk_opponent_two_20261011", "cfr30_risk_guided_20261011"),
        "minutes": (30, 60, 90, 120, 180, 240, 300, 360, 420, 480, 540),
    },
    "width": {
        "title": "30 claims: recursive Q width 256 versus 512",
        "description": "Matched five-minute prefix; only the Q-network hidden width changes.",
        "labels": {"recursive": "Recursive Q 256", "recursive512": "Recursive Q 512"},
        "colors": {"recursive": "#1769aa", "recursive512": "#d97706"},
        "comparison": ("recursive512", "recursive"),
        "minutes": (30, 60, 90, 120, 180, 240, 300, 360, 420, 480, 540),
    },
    "recursive": {
        "title": "30 claims: own-only versus recursive Q",
        "description": "Fresh 5-minute prefix; own-only reached 120 and recursive Q reached 540 measured minutes.",
        "labels": {"own": "Own-only Q", "recursive": "Recursive Q"},
        "colors": {"own": "#1769aa", "recursive": "#d97706"},
        "comparison": ("recursive", "own"),
        "minutes": (30, 60, 90, 120),
    },
    "previous": {
        "title": "30 claims: zero versus learned Q",
        "description": "Shared 30-minute prefix; matched C0 and CQ forks.",
        "labels": {"prefix": "Shared prefix", "c0": "C0: zero", "cq": "CQ: learned Q"},
        "colors": {"prefix": "#667085", "c0": "#1769aa", "cq": "#d97706"},
        "comparison": ("cq", "c0"),
        "minutes": (60, 90, 120),
    },
}
REFERENCE_COLOR = "#7155a3"
ORIGINAL_ARM = "cfr30_5090_inverse_rebalanced_20261006"
FORK_ARM = "cfr30_5090_lr1e4_fork_0210_20261006"


def read_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(path: Path) -> list[dict]:
    try:
        with path.open(encoding="utf-8") as source:
            return [json.loads(line) for line in source if line.strip()]
    except (OSError, ValueError):
        return []


def reference_trajectory(reference_root: Path) -> list[dict]:
    evaluations = read_json(reference_root / "5090_eval_summary.json", [])
    scores = {(row.get("arm"), row.get("snapshot")): row for row in evaluations}
    trajectory = []
    for filename, arm in (("5090_snapshots.jsonl", ORIGINAL_ARM),
                          ("5090_fork_snapshots.jsonl", FORK_ARM)):
        for snapshot in read_jsonl(reference_root / filename):
            minute = int(snapshot["snapshot"][:-1])
            if (arm == ORIGINAL_ARM and minute > 210) or (arm == FORK_ARM and minute <= 210):
                continue
            score = scores.get((arm, snapshot["snapshot"]))
            if score is not None:
                trajectory.append({**score, "iteration": snapshot["iteration"],
                                   "measured_training_min": snapshot["measured_training_min"]})
    return sorted(trajectory, key=lambda row: row["iteration"])


def state(inbox: Path, evaluation_root: Path, reference_root: Path,
          view: str = "risk") -> dict:
    if view not in EXPERIMENTS:
        raise ValueError(f"Unknown dashboard view: {view}")
    experiment = EXPERIMENTS[view]
    arms = {}
    for name in experiment["labels"]:
        directory = inbox / name
        arms[name] = {
            "summary": read_json(directory / "summary.json", {}),
            "training": read_jsonl(directory / "training.jsonl"),
            "snapshots": read_jsonl(directory / "snapshots.jsonl"),
            "q_fit": read_jsonl(directory / "q_fit.jsonl"),
            "risk_fit": read_jsonl(directory / "risk_fit.jsonl"),
            "vm": read_json(directory / "VM_STATUS.json", {}),
        }
    evaluations = read_json(evaluation_root / "precise_evaluations" / "summary.json", [])
    return {"arms": arms,
            "evaluations": [row for row in evaluations if row.get("arm") in arms],
            "reference": reference_trajectory(reference_root),
            "view": view, "experiment": experiment}


def figure(data: dict) -> bytes:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), layout="constrained")
    labels = data["experiment"]["labels"]
    colors = data["experiment"]["colors"]
    latest_iteration = max(
        (arm["training"][-1]["iteration"] for arm in data["arms"].values() if arm["training"]),
        default=0,
    )
    latest_minute = max(
        (arm["training"][-1]["measured_training_min"]
         for arm in data["arms"].values() if arm["training"]), default=0,
    )
    for axis, field, limit in ((axes[0, 0], "iteration", latest_iteration),
                               (axes[0, 1], "measured_training_min", latest_minute)):
        reference = [row for row in data["reference"]
                     if isinstance(row.get(field), (int, float))
                     and math.isfinite(row[field])
                     and isinstance(row.get("discovered_exploitability"), (int, float))
                     and math.isfinite(row["discovered_exploitability"])
                     and isinstance(row.get("half_width_95"), (int, float))
                     and math.isfinite(row["half_width_95"])]
        if reference:
            axis.errorbar(
                [row[field] for row in reference],
                [row["discovered_exploitability"] for row in reference],
                yerr=[row["half_width_95"] for row in reference],
                color=REFERENCE_COLOR, marker="s", linestyle="--", capsize=2,
                label="Prior best recipe (full expansion)",
            )
        for name, arm in data["arms"].items():
            snapshots = {row["snapshot"]: row for row in arm["snapshots"]}
            pairs = [(row, snapshots[row["snapshot"]]) for row in data["evaluations"]
                     if row.get("arm") == name and row.get("snapshot") in snapshots
                     and isinstance(row.get("discovered_exploitability"), (int, float))
                     and math.isfinite(row["discovered_exploitability"])
                     and isinstance(row.get("half_width_95"), (int, float))
                     and math.isfinite(row["half_width_95"])]
            pairs.sort(key=lambda pair: pair[1]["iteration"])
            if not pairs:
                continue
            axis.errorbar(
                [snapshot[field] for row, snapshot in pairs],
                [row["discovered_exploitability"] for row, snapshot in pairs],
                yerr=[row["half_width_95"] for row, snapshot in pairs],
                color=colors[name], marker="o", capsize=3, label=labels[name],
            )
        axis.set(xlabel="CFR+ iteration" if field == "iteration" else "Training minutes",
                 ylabel="Depth-2 score (log scale)", yscale="log")
        axis.set_title("Equal-iteration comparison" if field == "iteration" else
                       "Equal-training-time comparison")
        reference_limit = max((row[field] for row in reference), default=0)
        axis.set_xlim(left=0, right=max(limit * 1.15, reference_limit * 1.03, 1))
        if limit > 0 and reference_limit > limit * 1.15:
            axis.axvline(limit, color="#667085", linestyle=":", linewidth=1,
                         label="Current run frontier")
        axis.grid(alpha=0.25)
        if axis.has_data():
            axis.legend(fontsize=8)

    for name, arm in data["arms"].items():
        training = arm["training"]
        if training:
            sampled = training[::max(1, len(training) // 500)]
            axes[1, 0].plot([row["measured_training_min"] for row in sampled],
                            [row["iteration"] for row in sampled],
                            color=colors[name], label=labels[name])
    axes[1, 0].set(title="CFR+ progress", xlabel="Training minutes", ylabel="Iteration")
    axes[1, 0].grid(alpha=0.25)
    if axes[1, 0].has_data():
        axes[1, 0].legend(fontsize=8)

    if data["view"] in {"risk", "opponent", "decision"}:
        for name, arm in data["arms"].items():
            rows = [row for row in arm["risk_fit"]
                    if all(isinstance(row.get(key), (int, float))
                           and math.isfinite(row[key])
                           for key in ("validation_mse", "constant_validation_mse"))]
            if not rows:
                continue
            minutes = [row.get("measured_training_min", 0) for row in rows]
            axes[1, 1].plot(minutes, [row["validation_mse"] for row in rows],
                            color=colors[name], marker="o", markersize=3,
                            label=f"{labels[name]} risk model")
            axes[1, 1].plot(minutes, [row["constant_validation_mse"] for row in rows],
                            color=colors[name], linestyle="--", marker="x",
                            markersize=3, alpha=0.75,
                            label=f"{labels[name]} constant baseline")
        axes[1, 1].set(title="Risk held-out prediction error",
                       xlabel="Training minutes",
                       ylabel="MSE predicting squared Q-residual",
                       ylim=(0, None))
    else:
        for name, arm in data["arms"].items():
            rows = [row for row in arm["q_fit"] if "validation_mse" in row]
            if not rows:
                continue
            default_minute = 5 if data["view"] in {"recursive", "width"} else 30
            minutes = [row.get("measured_training_min", default_minute) for row in rows]
            axes[1, 1].plot(minutes, [row["validation_mse"] for row in rows],
                            color=colors[name], marker=".", label=labels[name])
            if name == data["experiment"]["comparison"][1]:
                axes[1, 1].plot(minutes, [row["zero_validation_mse"] for row in rows],
                                color="#667085", linestyle="--", label="Zero predictor")
        axes[1, 1].set(title="Q held-out error", xlabel="Training minutes", ylabel="MSE")
    axes[1, 1].grid(alpha=0.25)
    if axes[1, 1].has_data():
        axes[1, 1].legend(fontsize=8)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=125)
    plt.close(fig)
    return output.getvalue()


def page(data: dict, evaluation_root: Path) -> bytes:
    experiment = data["experiment"]
    labels = experiment["labels"]
    arm_rows = []
    for name, arm in data["arms"].items():
        latest = arm["training"][-1] if arm["training"] else {}
        summary = arm["summary"]
        vm = arm["vm"]
        minutes = latest.get("measured_training_min", summary.get("measured_training_s", 0) / 60)
        iteration = latest.get("iteration", summary.get("iteration", 0))
        q_ready = latest.get("q_ready")
        risk_ready = latest.get("risk_ready")
        disk_free = vm.get("disk_free_gib")
        disk_text = f"{disk_free:.1f} GiB" if isinstance(disk_free, (int, float)) else "—"
        q_text = "yes" if q_ready else "no" if q_ready is not None else "—"
        risk_text = "yes" if risk_ready else "no" if risk_ready is not None else "—"
        arm_rows.append(
            f"<tr><td>{labels[name]}</td><td>{escape(str(summary.get('status', 'queued')))}</td>"
            f"<td>{minutes:.1f}</td><td>{iteration:,}</td><td>{q_text}</td><td>{risk_text}</td>"
            f"<td>{len(arm['snapshots'])}</td><td>{disk_text}</td></tr>"
        )
    result_rows = []
    for row in sorted(data["evaluations"], key=lambda item: (int(item["snapshot"][:-1]), item["arm"])):
        estimate = row.get("discovered_exploitability")
        half_width = row.get("half_width_95")
        valid = (isinstance(estimate, (int, float)) and math.isfinite(estimate)
                 and isinstance(half_width, (int, float)) and math.isfinite(half_width))
        estimate_text = f"{estimate:.5f}" if valid else "INVALID (non-finite)"
        half_width_text = f"±{half_width:.5f}" if valid else "—"
        result_rows.append(
            f"<tr><td>{escape(row['snapshot'])}</td><td>{escape(labels.get(row['arm'], row['arm']))}</td>"
            f"<td>{estimate_text}</td>"
            f"<td>{half_width_text}</td>"
            f"<td>{row['completed_shards']}/{row['target_shards']}</td></tr>"
        )
    paired_rows = []
    left, right = experiment["comparison"]
    paired_minutes = experiment["minutes"]
    if data["view"] == "opponent":
        common_snapshots = (
            {row["snapshot"] for row in data["arms"][left]["snapshots"]}
            & {row["snapshot"] for row in data["arms"][right]["snapshots"]}
        )
        paired_minutes = sorted(
            int(snapshot[:-1]) for snapshot in common_snapshots
            if snapshot.endswith("m") and snapshot[:-1].isdigit()
        )
    for minute in paired_minutes:
        try:
            comparison = paired_difference(
                evaluation_root / "precise_evaluations",
                f"{left}_{minute:04d}m_average_policy",
                f"{right}_{minute:04d}m_average_policy", 90,
            )
        except ValueError:
            continue
        if not (math.isfinite(comparison["difference_left_minus_right"])
                and math.isfinite(comparison["standard_error"])):
            continue
        low, high = comparison["ci95"]
        paired_rows.append(
            f"<tr><td>{minute}m</td><td>{comparison['difference_left_minus_right']:+.5f}</td>"
            f"<td>[{low:+.5f}, {high:+.5f}]</td>"
            f"<td>{comparison['paired_shards']}/90</td></tr>"
        )
    latest_iteration = max(
        (arm["training"][-1]["iteration"] for arm in data["arms"].values() if arm["training"]),
        default=0,
    )
    reference_rows = []
    for row in data["reference"]:
        reference_rows.append(
            f"<tr><td>{row['snapshot']}</td><td>{row['iteration']:,}</td>"
            f"<td>{row['discovered_exploitability']:.5f}</td>"
            f"<td>±{row['half_width_95']:.5f}</td></tr>"
        )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="refresh" content="30">
<title>{experiment['title']}</title><style>
body{{font:15px system-ui,sans-serif;color:#182235;background:#f3f6fa;max-width:1500px;margin:24px auto;padding:0 18px}}
.card{{background:white;border:1px solid #e1e7ef;border-radius:12px;padding:18px;margin:16px 0}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{padding:9px;text-align:left;border-bottom:1px solid #e7ebf0}}th{{background:#f7f9fc}}
img{{width:100%}}small{{color:#667085}}nav a{{display:inline-block;margin-right:16px}}
</style></head><body><h1>{experiment['title']}</h1>
<nav><a href="/?view=decision">Decision-aware risk</a><a href="/?view=risk">Risk-guided vs recursive Q</a><a href="/?view=opponent">Opponent branching</a><a href="/?view=width">Q width 256 vs 512</a><a href="/?view=recursive">Own-only vs recursive Q</a><a href="/?view=previous">Earlier C0/CQ experiment</a></nav>
<p>{experiment['description']} Data refreshes every 30 seconds; trainer telemetry arrives about once per minute.</p>
<div class="card"><h2>Training</h2><table><tr><th>Arm</th><th>Status</th><th>Minutes</th><th>Iteration</th><th>Q active</th><th>Risk active</th><th>Snapshots</th><th>Trainer disk free</th></tr>{''.join(arm_rows)}</table></div>
<div class="card"><h2>Historical reference at equal iterations</h2>
<small>Purple is the previous best 5090 recipe, shown across its full recorded trajectory: the original run followed by its LR 1e-4 fork. The dotted vertical line marks the current run frontier. All points use the same depth-2 evaluator definition, but archived scores are not paired with these new scores. Root counts, action expansion, and other recipe choices differ, so this is context rather than an isolated baseline test.</small>
<img src="/plot.png?view={data['view']}" alt="Equal-iteration and equal-time depth-2 comparisons, training, and Q validation"></div>
<div class="card"><h2>Depth-2 evaluation</h2><small>Discovered exploitability is a responder lower bound, not exact exploitability. Error bars reflect Monte Carlo error only.</small>
<table><tr><th>Snapshot</th><th>Arm</th><th>Estimate</th><th>95% half-width</th><th>Shards</th></tr>{''.join(result_rows)}</table></div>
<div class="card"><h2>All prior-best reference points</h2>
<table><tr><th>Snapshot</th><th>Iteration</th><th>Estimate</th><th>95% half-width</th></tr>{''.join(reference_rows)}</table></div>
<div class="card"><h2>Paired {labels[left]} − {labels[right]}</h2><small>Negative favors {labels[left]}. Intervals use the same shard seeds for both policies; partial-shard estimates are provisional.</small>
<table><tr><th>Snapshot</th><th>Difference</th><th>95% interval</th><th>Paired shards</th></tr>{''.join(paired_rows)}</table></div>
</body></html>"""
    return html.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inbox", type=Path, default=Path("/srv/cfr30_action_value_inbox"))
    parser.add_argument("--evaluation-root", type=Path,
                        default=Path("/root/liars_poker/artifacts/cfr30_action_value_eval_20261009"))
    parser.add_argument("--reference-root", type=Path,
                        default=Path("/root/liars_poker/docs/data/cfr_plus_30_claim_first_run_20261003"))
    parser.add_argument("--port", type=int, default=8779)
    args = parser.parse_args()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            view = parse_qs(request.query).get("view", ["risk"])[0]
            if view not in EXPERIMENTS:
                self.send_error(404, "Unknown dashboard view")
                return
            data = state(args.inbox, args.evaluation_root, args.reference_root, view)
            if request.path == "/plot.png":
                body, content_type = figure(data), "image/png"
            else:
                body, content_type = page(data, args.evaluation_root), "text/html; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    print(f"Dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
