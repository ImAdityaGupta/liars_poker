#!/usr/bin/env python3
"""Compare the combined arm with the saved O-inverse control."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import monitor_cfr_plus_18_neural_recipe_ablations as monitor

monitor.ARMS = ("O_inverse", "O_inverse_P")
monitor.COLORS = {"O_inverse": "#64748b", "O_inverse_P": "#be123c"}
monitor.PAGE = monitor.PAGE.replace("18-claim neural recipe ablations",
                                    "18-claim combined recipe")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--allow-exact", action="store_true")
    variant, remaining = parser.parse_known_args()
    sys.argv[1:] = remaining
    if variant.allow_exact:
        monitor.ARMS = ("O_inverse_P",)
        monitor.FIRST_PLAYER_VALUE = None
        monitor.PAGE = monitor.PAGE.replace("18-claim", "18e-claim")
        start = monitor.PAGE.index("The two seat contributions")
        end = monitor.PAGE.index("</small>", start)
        monitor.PAGE = (monitor.PAGE[:start] +
                        "Seat plots show exact BR win probabilities; the 18e game value is not assumed." +
                        monitor.PAGE[end:])
    monitor.main()
