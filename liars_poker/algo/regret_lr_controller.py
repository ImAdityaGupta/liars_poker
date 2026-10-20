"""Per-player learning-rate control from visited regret fitting outcomes."""

from __future__ import annotations

import math


class AdaptiveRegretLRController:
    def __init__(
        self,
        learning_rates: tuple[float, float] = (1e-3, 1e-3),
        ratio_ema: tuple[float | None, float | None] = (None, None),
    ) -> None:
        self.learning_rates = [float(rate) for rate in learning_rates]
        self.ratio_ema = list(ratio_ema)
        self.last_metrics: list[dict | None] = [None, None]

    def observe(self, metrics: list[dict | None]) -> None:
        if len(metrics) != 2:
            raise ValueError("Expected regret fit metrics for both players")
        self.last_metrics = [dict(row) if row is not None else None for row in metrics]
        for player, row in enumerate(metrics):
            if row is None:
                continue
            needed = float(row["n"])
            error = float(row["e"])
            ratio = row["r"]
            if not math.isfinite(needed) or not math.isfinite(error):
                raise FloatingPointError("Non-finite regret fit error")
            if ratio is not None:
                ratio = float(ratio)
                if not math.isfinite(ratio):
                    raise FloatingPointError("Non-finite regret fit movement ratio")
                previous = self.ratio_ema[player]
                self.ratio_ema[player] = ratio if previous is None else 0.9 * previous + 0.1 * ratio
            smoothed = self.ratio_ema[player]
            if error > needed or (smoothed is not None and smoothed > 0.95):
                self.learning_rates[player] *= 0.9
            elif smoothed is not None and smoothed < 0.70:
                self.learning_rates[player] *= 1.05
            self.learning_rates[player] = min(1e-3, max(1e-5, self.learning_rates[player]))

    def state_dict(self) -> dict:
        return {
            "learning_rates": list(self.learning_rates),
            "ratio_ema": list(self.ratio_ema),
            "last_metrics": self.last_metrics,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "AdaptiveRegretLRController":
        controller = cls(tuple(state["learning_rates"]), tuple(state["ratio_ema"]))
        controller.last_metrics = state.get("last_metrics", [None, None])
        return controller
