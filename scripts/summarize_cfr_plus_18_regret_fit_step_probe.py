#!/usr/bin/env python3
"""Summarise the regret-fit probe: one row per (K, player, steps, lr, batch), averaged over fit seeds.

Signed columns ("share to ideal") give the fraction of the distance to the policy a perfect
table would hold in expectation after this iteration that the fit closed: 1 is perfect, 0 is no
progress, negative means the fit moved the policy away. "table" is what an actual table update
(the sampled targets at visited sets, no change elsewhere) achieves on the same iteration.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs" / "data" / "cfr_plus_18_regret_fit_step_probe_20261005" / "probe_O_signed.json"

KEYS = [
    ("visited_pooled_relative_error", "rel err", 100, "{:.3f}%"),
    ("visited_pooled_relative_change", "moved", 100, "{:.3f}%"),
    ("visited_share_to_ideal_own", "vis share", 1, "{:+.2f}"),
    ("unvisited_share_to_ideal_own", "unvis share", 1, "{:+.2f}"),
    ("visited_share_to_ideal_onpolicy", "vis on-pol", 1, "{:+.2f}"),
    ("unvisited_policy_drift_own_reach_weighted", "unvis drift", 1, "{:.5f}"),
    ("fit_s", "fit s", 1, "{:.2f}"),
]


def main() -> None:
    data = json.loads(PATH.read_text(encoding="utf-8"))
    groups = defaultdict(list)
    for row in data["rows"]:
        groups[(row["k"], row["player"], row["steps"], row.get("lr"), row.get("batch"))].append(row)
    print(f"checkpoint iteration {data['iteration']}, scheduled K {data['scheduled_k']}")
    for v in data.get("validation", []):
        print("validation", v)
    last = None
    for key in sorted(groups, key=lambda g: (g[0], g[1], g[2], -(g[3] or 0), g[4] or 0)):
        k, player, steps, lr, batch = key
        rows = groups[key]
        if (k, player) != last:
            r = rows[0]
            print(f"\nK={k} player {player}: {r['rows']} rows, {r['visited_sets']} sets; "
                  f"unvisited own-reach share {r['unvisited_own_reach_share']:.3f}; "
                  f"ideal update size (own-reach TV) visited {r['visited_ideal_update_size_own']:.5f}, "
                  f"unvisited {r['unvisited_ideal_update_size_own']:.5f}; "
                  f"table share visited {r['visited_table_share_to_ideal_own']:+.2f} (own), "
                  f"{r['visited_table_share_to_ideal_onpolicy']:+.2f} (on-policy)")
            print(f"{'steps':>5} {'lr':>7} | " + " | ".join(f"{label:>11}" for _, label, _, _ in KEYS))
            last = (k, player)
        values = []
        for name, _, scale, fmt in KEYS:
            vals = [r[name] * scale for r in rows if r.get(name) is not None]
            values.append(fmt.format(sum(vals) / len(vals)) if vals else "-")
        print(f"{steps:>5} {lr if lr else 0:>7.0e} | " + " | ".join(f"{v:>11}" for v in values))


if __name__ == "__main__":
    main()
