"""Summarize fixed-attacker first-response crossplay and root contributions."""
from __future__ import annotations

import json
from pathlib import Path


ROOT = Path("artifacts/cfr69_first_response_crossplay_20261021")
ATTACKERS = ("p22_b", "p01", "p04", "guarded100")


def main() -> None:
    for attacker in ATTACKERS:
        path = ROOT / attacker / "result.json"
        if not path.exists():
            print(f"{attacker}: pending")
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        print(f"\nP2 attacker built against {attacker}:")
        for target, score in result["p1_win"].items():
            print(f"  {target}: P1 win {100*score['mean']:.3f}%")
        for target, score in result["candidate_minus_p22_b"].items():
            roots = result["root_attribution"][target]["roots"]
            signs = (sum(x["whole_game_p1_delta"] < 0 for x in roots),
                     sum(x["whole_game_p1_delta"] > 0 for x in roots))
            top = sorted(roots, key=lambda x: x["whole_game_p1_delta"],
                         reverse=score["mean"] > 0)[:10]
            top_sum = sum(x["whole_game_p1_delta"] for x in top)
            print(f"  {target} - p22_b: {100*score['mean']:+.3f} pp "
                  f"[{100*score['ci95'][0]:+.3f}, {100*score['ci95'][1]:+.3f}]; "
                  f"negative/positive roots {signs[0]}/{signs[1]}; "
                  f"top-ten contribution {100*top_sum:+.3f} pp")
            print("    largest roots: " + ", ".join(
                f"({r['c']},{r['r']}): {100*r['whole_game_p1_delta']:+.3f} pp"
                for r in top[:5]))
            print(f"    panel reach {sum(x['reach'] for x in roots):.3f}; "
                  f"outside max abs difference "
                  f"{result['root_attribution'][target]['outside_panel_max_abs_difference']:.2e}")


if __name__ == "__main__":
    main()
