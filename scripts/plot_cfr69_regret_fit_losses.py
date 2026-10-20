"""Regret-fit loss and fit-quality figures for the 69-claim unit-weight arms.

Reads the frozen per-iteration export ``docs/data/cfr69_regret_fit_logs_20261015.jsonl.gz``
(written by ``scripts/export_cfr69_regret_fit_logs.py``) and the depth-one scores in
``docs/data/cfr69_unit_weight_trajectories_20261015.json``. Nothing here trains or evaluates.
"""

from __future__ import annotations

import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_screen_allocation import FIGURES, UNIT_ARMS, UNIT_DATA, place_labels  # noqa: E402

LOGS = ROOT / "docs/data/cfr69_regret_fit_logs_20261015.jsonl.gz"
Q_FITS = ROOT / "docs/data/cfr69_unit_weight_q_fits_20261015.json"
PLAYERS = (("p1", "First player", "#2a78d6"), ("p2", "Second player", "#eb6834"))
ORDER = ["W1-8", "A1_L6", "A2_L10", "A3_F48", "A4_F96", "A5_L6_F48",
         "Wsqrt-8", "W1-42", "A6_8_4", "A7_12_12", "A8_Q2", "A9_E1M_F48"]
GROUPS = (("Fit steps and LR (all full/8/8)", ("W1-8", "A1_L6", "A2_L10", "A3_F48", "A4_F96", "A5_L6_F48")),
          ("Weights, expansion, Q and iteration size",
           ("W1-8", "Wsqrt-8", "W1-42", "A6_8_4", "A7_12_12", "A8_Q2", "A9_E1M_F48")))


def load():
    lines = gzip.open(LOGS, "rt", encoding="utf-8").read().splitlines()
    fields = json.loads(lines[0])["fields"]
    arms = collections.defaultdict(list)
    for line in lines[1:]:
        row = dict(zip(fields, json.loads(line)))
        for player, _, _ in PLAYERS:
            row[f"closed_{player}"] = 1 - row[f"e_{player}"] / row[f"n_{player}"]
        arms[row["arm"]].append(row)
    for rows in arms.values():
        rows.sort(key=lambda row: row["iteration"])
    return arms


def rolling_median(values, window):
    half = window // 2
    return [statistics.median(values[max(0, i - half):i + half + 1]) for i in range(len(values))]


def window_for(arm):
    return 21 if arm == "A9_E1M_F48" else 101


def style(axis, logy=True):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_xscale("log")
    if logy:
        axis.set_yscale("log")
    axis.grid(which="major", color="#dfe4eb", linewidth=.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    if logy:
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        axis.yaxis.set_minor_formatter(NullFormatter())


def save(figure, name, caption):
    import matplotlib.pyplot as plt
    figure.text(.5, .01, caption, ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(name)


def raw_panels(arms, key, name, ylabel, caption, logy, ylim):
    """One panel per arm: every iteration as a faint dot, running median as a line, both players."""
    import matplotlib.pyplot as plt
    q_fits = json.loads(Q_FITS.read_text(encoding="utf-8"))
    figure, grid = plt.subplots(3, 4, figsize=(17, 11), sharex=True, sharey=True)
    figure.subplots_adjust(bottom=.08, hspace=.28, wspace=.06)
    for axis, arm in zip(grid.ravel(), ORDER):
        for index, fit in enumerate(q_fits.get(arm, [])):
            axis.axvline(fit["iteration"], color="#7d8794", linewidth=.6, linestyle=":", zorder=0,
                         label="Q refit" if index == 0 and arm == ORDER[0] else None)
        rows = arms[arm]
        x = [row["iteration"] for row in rows]
        for player, label, color in PLAYERS:
            y = [row[f"{key}_{player}"] for row in rows]
            axis.scatter(x, y, s=1.2, color=color, alpha=.12, linewidths=0, rasterized=True)
            axis.plot(x, rolling_median(y, window_for(arm)), color=color, linewidth=1.6, label=label)
        style(axis, logy)
        axis.set_title(UNIT_ARMS[arm][0], fontsize=10)
        axis.set_ylim(*ylim)
        axis.set_xlim(8, 2.4e4)
    for axis in grid[:, 0]:
        axis.set_ylabel(ylabel)
    for axis in grid[-1]:
        axis.set_xlabel("CFR+ iteration")
    grid[0, 0].legend(loc="upper right", frameon=False, fontsize=8.5)
    save(figure, name, caption)


def median_overlay(arms, key, name, ylabel, caption, logy, ylim):
    """Running medians of every arm, one row per player, one column per group."""
    import matplotlib.pyplot as plt
    figure, grid = plt.subplots(2, 2, figsize=(16, 10.5), sharex=True, sharey=True)
    figure.subplots_adjust(bottom=.08, hspace=.18, wspace=.05)
    labels = []
    for row_index, (player, player_label, _) in enumerate(PLAYERS):
        for col_index, (title, members) in enumerate(GROUPS):
            axis = grid[row_index, col_index]
            for arm in members:
                rows = arms[arm]
                x = [row["iteration"] for row in rows]
                y = rolling_median([row[f"{key}_{player}"] for row in rows], window_for(arm))
                text, color = UNIT_ARMS[arm]
                axis.plot(x, y, color=color, linewidth=1.6, linestyle="--" if arm.startswith("W") else "-")
                labels.append(axis.annotate(text.split(":")[0], (x[-1], y[-1]), xytext=(10, 0),
                                            textcoords="offset points", fontsize=7.5, color="#3a4656",
                                            va="center",
                                            arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                                        "shrinkA": 0, "shrinkB": 3}))
            style(axis, logy)
            axis.set_ylim(*ylim)
            axis.set_xlim(8, 5e4)
            axis.set_title(f"{player_label}: {title}", fontsize=10.5)
        grid[row_index, 0].set_ylabel(ylabel)
    for axis in grid[-1]:
        axis.set_xlabel("CFR+ iteration")
    place_labels(figure, labels)
    save(figure, name, caption)


def late_versus_score(arms):
    """Late fit diagnostics against each arm's depth-one score at 1B nominal edges."""
    import matplotlib.pyplot as plt
    unit = json.loads(UNIT_DATA.read_text(encoding="utf-8"))["arms"]
    figure, axes = plt.subplots(1, 3, figsize=(17, 5.6), sharey=True)
    figure.subplots_adjust(bottom=.2, wspace=.06)
    panels = (("loss", "Mean regret-fit loss, both players", True),
              ("closed", "Share of gap closed per fit, both players", False),
              ("r", "Movement ratio r, both players", False))
    labels = []
    summary = {}
    for axis, (key, xlabel, logx) in zip(axes, panels):
        for arm in ORDER:
            last = 1000 if arm == "A9_E1M_F48" else 5000
            score = next((s for s in unit[arm]["snapshots"] if s["iteration"] == last), None)
            window = [row for row in arms[arm] if last - (99 if last == 1000 else 499) <= row["iteration"] <= last]
            if score is None or not window:
                continue
            value = statistics.mean(statistics.median(row[f"{key}_{player}"] for row in window)
                                    for player, _, _ in PLAYERS)
            summary.setdefault(arm, {})[key] = value
            summary[arm]["score"] = score["score"]
            text, color = UNIT_ARMS[arm]
            axis.errorbar(value, score["score"], yerr=[[score["score"] - score["low"]], [score["high"] - score["score"]]],
                          fmt="o", color=color, ecolor=color, markersize=7, capsize=2,
                          markerfacecolor="white" if arm.startswith("W") else color)
            labels.append(axis.annotate(text.split(":")[0], (value, score["score"]), xytext=(8, 0),
                                        textcoords="offset points", fontsize=7.5, color="#3a4656", va="center"))
        axis.set(xscale="log" if logx else "linear", xlabel=xlabel)
        axis.grid(color="#dfe4eb", linewidth=.7)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    axes[0].set_ylabel("Depth-one CALL score at 1B nominal edges")
    place_labels(figure, labels)
    save(figure, "regret_fit_69_late_diagnostics_vs_score.png",
         "x: median over iterations 4,501-5,000 (A9: 901-1,000), averaged over players. y: score at the same point "
         "(1B nominal edges), 95% scoring interval. Hollow: Stage A.")
    return summary


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.facecolor": "white"})
    arms = load()
    raw_panels(arms, "loss", "regret_fit_69_loss_raw.png", "Mean regret-fit loss",
               "Every logged iteration as a faint dot; line: running median over 101 iterations (A9: 21). "
               "Dotted verticals: recursive-Q refits. One panel per arm, both players. Log-log, shared axes.", True, (.05, 6))
    median_overlay(arms, "loss", "regret_fit_69_loss_medians.png", "Mean regret-fit loss (running median)",
                   "Running median over 101 iterations (A9: 21). Dashed: Stage A arms. Colours follow the dashboard.",
                   True, (.05, 6))
    raw_panels(arms, "closed", "regret_fit_69_closed_raw.png", "Share of gap closed by the fit, 1 − e/n",
               "Every logged iteration as a faint dot; line: running median. Dotted verticals: recursive-Q refits. "
               "Measured on that iteration's visited information sets, before and after its fit.", False, (-.15, .45))
    median_overlay(arms, "closed", "regret_fit_69_closed_medians.png", "Share of gap closed, 1 − e/n (running median)",
                   "Running median over 101 iterations (A9: 21). Dashed: Stage A arms.", False, (-.15, .45))
    summary = late_versus_score(arms)
    for arm, values in summary.items():
        print(f"{arm:11s} " + " ".join(f"{k} {v:.4f}" for k, v in values.items()))


if __name__ == "__main__":
    main()
