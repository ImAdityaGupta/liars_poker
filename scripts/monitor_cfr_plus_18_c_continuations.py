#!/usr/bin/env python3
"""Dashboard for paired continuations of neural CFR+ arm C."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import monitor_cfr_plus_18_neural_recipe_ablations as monitor

monitor.ARMS = ("C_plus_lo", "C_plus_hi")
monitor.COLORS = {"C_plus_lo": "#2563eb", "C_plus_hi": "#d97706"}
monitor.PAGE = monitor.PAGE.replace("18-claim neural recipe ablations",
                                    "18-claim C continuations: regret learning rate")

if __name__ == "__main__":
    monitor.main()
