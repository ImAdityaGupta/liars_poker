from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / "artifacts/cfr69_expansion_profile_20261014"
    reports = {workload: json.loads((source / f"{workload}.json").read_text())
               for workload in ("initial", "late")}
    extra = source / "wide_batch128/initial.json"
    if extra.exists():
        reports["wide_batch128"] = json.loads(extra.read_text())
    expandable = source / "wide_expandable/initial.json"
    if expandable.exists():
        reports["wide_expandable"] = json.loads(expandable.read_text())
    arms = ["historical_full_2", "E42", "E82", "E43", "wide_20_10_2"]
    labels = ["full/2", "full/4/2", "full/8/2", "full/4/3", "full/20/10/2"]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for axis, workload in zip(axes, ("initial", "late")):
        for nominal, offset, color in ((2048, -0.24, "#0072B2"),
                                       (4096, 0, "#D55E00"), (8192, 0.24, "#009E73")):
            for position, arm in enumerate(arms):
                row = next((row for row in reports[workload]["results"]
                            if row["arm"] == arm and row["nominal_k"] == nominal), None)
                if row and row["status"] == "complete":
                    axis.bar(position + offset, row["wall_s"], width=0.23, color=color,
                             label=f"K={nominal}" if position == 0 else None)
                elif row:
                    axis.text(position + offset, 0.5, "not completed", rotation=90,
                              ha="center", va="bottom", fontsize=7, color=color)
        axis.set_xticks(range(len(arms)), labels, rotation=18)
        axis.set_xlim(-0.6, len(arms) - 0.4)
        axis.set_yscale("log")
        axis.set_ylim(0.4, 35)
        axis.set_ylabel("Complete iteration seconds (log scale)")
        axis.set_title("Fresh networks, no Q" if workload == "initial" else "L1 final networks, ready Q")
        axis.legend()
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Short expansion timings: same roots within each K, microbatch 1024", fontsize=12)
    figure.savefig(ROOT / "docs/figures/cfr69_expansion_profile_20261014.png", dpi=170)
    plt.close(figure)
    (ROOT / "docs/data/cfr69_expansion_profile_20261014.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
