#!/usr/bin/env python3
"""Dashboard for the 18-claim adaptive regret-rate comparison."""
from __future__ import annotations

import argparse
import bisect
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import sys
from urllib.parse import urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import monitor_cfr_plus_18_neural_recipe_ablations as base


base.ARMS = ("O_inverse_P", "O_inverse_P_adaptive")
base.COLORS = {"O_inverse_P": "#2563eb", "O_inverse_P_adaptive": "#dc2626"}


def scores_figure(root: Path, reference_o4: Path) -> bytes:
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    series = [("Long O_inverse_P O4", base.rows(reference_o4), "#475569", "-", 2.2)]
    for arm in base.ARMS:
        for kind, style, opacity in base.KINDS:
            series.append((f"{arm} {kind}", base.rows(root / arm / f"evaluations_{kind}.jsonl"),
                           base.COLORS[arm], style, 1.4 if kind == "o4" else 0.9))
    for label, rows, color, style, width in series:
        if not rows:
            continue
        x = [row["iteration"] for row in rows]
        values = (
            [row["exploitability"] for row in rows],
            [row["p_first"] - 0.5373 for row in rows],
            [row["p_second"] - (1 - 0.5373) for row in rows],
        )
        for axis, y in zip(axes, values):
            axis.plot(x, y, style, color=color, linewidth=width, label=label,
                      marker="x", markersize=4, markeredgewidth=0.8)
    for axis, title in zip(axes, ("Total", "First-player contribution", "Second-player contribution")):
        axis.set(title=title, xlabel="CFR+ iteration", ylabel="Exact exploitability")
        axis.grid(alpha=0.2)
    axes[0].set_yscale("log")
    for axis in axes[1:]:
        axis.set_yscale("symlog", linthresh=0.0001)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    output = BytesIO()
    figure.savefig(output, format="png", dpi=125)
    plt.close(figure)
    return output.getvalue()


def roots_figure(root: Path, reference_o4: Path, reference_training: Path) -> bytes:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    series = [("Long O_inverse_P O4", base.rows(reference_o4),
               base.rows(reference_training), "#475569", "-")]
    for arm in base.ARMS:
        raw_training = base.rows(root / arm / "training.jsonl")
        training, cumulative = [], [0, 0]
        for row in raw_training:
            copied = dict(row)
            if "cumulative_roots" not in copied:
                increments = copied.get("roots", [0, 0])
                cumulative = [total + increment for total, increment in zip(cumulative, increments)]
                copied["cumulative_roots"] = cumulative
            training.append(copied)
        for kind, style, _ in base.KINDS:
            series.append((f"{arm} {kind}",
                           base.rows(root / arm / f"evaluations_{kind}.jsonl"),
                           training, base.COLORS[arm], style))
    for label, scores, training, color, style in series:
        if not scores or not training:
            continue
        iterations = [row["iteration"] for row in training]
        roots_x, exploits_y = [], []
        for score in scores:
            index = bisect.bisect_right(iterations, score["iteration"]) - 1
            if index < 0 or score["exploitability"] <= 0:
                continue
            cumulative = training[index].get("cumulative_roots", training[index].get("roots"))
            if cumulative is None:
                continue
            mean_roots = sum(cumulative) / 2 if isinstance(cumulative, list) else float(cumulative)
            if mean_roots > 0:
                roots_x.append(mean_roots)
                exploits_y.append(score["exploitability"])
        if roots_x:
            axis.plot(roots_x, exploits_y, linestyle=style, color=color,
                      linewidth=1.5, marker="x", markersize=4,
                      markeredgewidth=0.8, label=label)
    axis.set(xscale="log", yscale="log",
             xlabel="Mean cumulative roots per player (log)",
             ylabel="Exact exploitability (log)",
             title="Exploitability by cumulative roots")
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(fontsize=8)
    figure.tight_layout()
    output = BytesIO()
    figure.savefig(output, format="png", dpi=130)
    plt.close(figure)
    return output.getvalue()


def controller_figure(root: Path) -> bytes:
    figure, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    for arm in base.ARMS:
        rows = base.rows(root / arm / "training.jsonl")
        if not rows:
            continue
        for player in (0, 1):
            x = [row["iteration"] for row in rows]
            rates = [row.get("regret_learning_rates", [None, None])[player] for row in rows]
            ratios = [
                (row.get("regret_fit_metrics") or [None, None])[player]
                for row in rows
            ]
            style = "-" if player == 0 else "--"
            label = f"{arm} P{player + 1}"
            axes[0].plot(x, rates, style, color=base.COLORS[arm], label=label)
            axes[1].plot(x, [metric["r"] if metric else None for metric in ratios],
                         style, color=base.COLORS[arm], label=label, alpha=0.7)
    axes[0].set(xlabel="CFR+ iteration", ylabel="Regret learning rate")
    axes[0].set_yscale("log")
    axes[1].axhspan(0.7, 0.95, color="#dcfce7", alpha=0.7)
    axes[1].set(xlabel="CFR+ iteration", ylabel="Fit movement / needed change")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.tight_layout()
    output = BytesIO()
    figure.savefig(output, format="png", dpi=125)
    plt.close(figure)
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--reference-o4", type=Path, default=ROOT / "docs/data/cfr_plus_18_combined_recipe_20261006/O_inverse_P/evaluations_o4.jsonl")
    parser.add_argument("--reference-training", type=Path, default=ROOT / "docs/data/cfr_plus_18_combined_recipe_20261006/O_inverse_P/training_work_thinned.jsonl")
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    page = base.PAGE.replace("18-claim neural recipe ablations", "18-claim adaptive regret LR")
    page = page.replace(
        "Solid: O4; dashed: online average; dotted: current regret-matched policy.",
        "Gray: long O_inverse_P O4 reference (17,500 iterations); blue: new 1,000-iteration control; red: adaptive arm. Solid: O4; dashed: online average; dotted: current policy.",
    )
    page = page.replace(
        '<div class="card"><h2>Measured training cost</h2>',
        '<div class="card"><h2>Exploitability by cumulative roots</h2>'
        '<small>Both axes are logarithmic. X is the mean cumulative roots across seats; rebalanced-root runs give the seats unequal work, so treat this as a rough scale rather than a compute match.</small>'
        '<img id="root-scores" src="/root-scores.png"></div>'
        '<div class="card"><h2>Regret fit and learning rate</h2>'
        '<img id="controller" src="/controller.png"></div>'
        '<div class="card"><h2>Measured training cost</h2>',
    )
    page = page.replace(
        "document.getElementById('cost').src='/cost.png?t='+t",
        "document.getElementById('cost').src='/cost.png?t='+t;"
        "document.getElementById('controller').src='/controller.png?t='+t;"
        "document.getElementById('root-scores').src='/root-scores.png?t='+t",
    )

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body, mime = page.encode(), "text/html; charset=utf-8"
            elif path == "/api":
                body, mime = json.dumps(base.snapshot(root)).encode(), "application/json"
            elif path in ("/scores.png", "/cost.png", "/controller.png", "/root-scores.png"):
                with base.PLOT_LOCK:
                    if path == "/scores.png":
                        body = scores_figure(root, args.reference_o4)
                    elif path == "/controller.png":
                        body = controller_figure(root)
                    elif path == "/root-scores.png":
                        body = roots_figure(root, args.reference_o4, args.reference_training)
                    else:
                        body = base.figure(root, "cost")
                mime = "image/png"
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

    print(f"Adaptive dashboard: http://127.0.0.1:{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
