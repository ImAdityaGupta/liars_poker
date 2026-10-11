#!/usr/bin/env python3
"""Dashboard for paired O-recipe regret learning-rate schedules."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import monitor_cfr_plus_18_neural_recipe_ablations as monitor

monitor.ARMS = ("O_control", "O_sqrt", "O_inverse")
monitor.COLORS = {"O_control": "#64748b", "O_sqrt": "#2563eb",
                  "O_inverse": "#d97706"}
monitor.PAGE = monitor.PAGE.replace("18-claim neural recipe ablations",
                                    "18-claim regret learning-rate schedules")

if __name__ == "__main__":
    monitor.main()
