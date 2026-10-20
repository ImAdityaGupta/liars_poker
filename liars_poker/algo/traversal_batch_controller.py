from __future__ import annotations

import math
from statistics import median


def _largest_step(current: int, roots: int) -> int:
    upper = min(roots, math.floor(current * 1.5))
    if upper <= current:
        return current
    if current < 32:
        return upper
    return max(current, upper // 16 * 16)


def _candidates(current: int, roots: int):
    upper = _largest_step(current, roots)
    if current < 32:
        return range(upper, current, -1)
    return range(upper, current, -16)


class TraversalBatchController:
    def __init__(self, batches: tuple[int, int], total_memory: int, *, window: int = 5,
                 memory_fraction: float = 0.85) -> None:
        if len(batches) != 2 or min(batches) <= 0 or total_memory <= 0 or window <= 0:
            raise ValueError("Invalid traversal batch controller settings")
        self.batches = list(batches)
        self.total_memory = total_memory
        self.window = window
        self.memory_fraction = memory_fraction
        self.samples = [[], []]
        self.previous_rates = [None, None]
        self.previous_sizes = [None, None]
        self.cooldown = [0, 0]
        self.ceilings = [total_memory, total_memory]
        self.completed = 0

    def state_dict(self) -> dict:
        return {
            "batches": list(self.batches), "total_memory": self.total_memory,
            "window": self.window, "memory_fraction": self.memory_fraction,
            "samples": self.samples, "previous_rates": self.previous_rates,
            "previous_sizes": self.previous_sizes, "cooldown": self.cooldown,
            "ceilings": self.ceilings,
            "completed": self.completed,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> TraversalBatchController:
        controller = cls(tuple(state["batches"]), state["total_memory"],
                         window=state["window"], memory_fraction=state["memory_fraction"])
        for key in ("samples", "previous_rates", "previous_sizes", "cooldown", "completed"):
            setattr(controller, key, state[key])
        controller.ceilings = state.get("ceilings", controller.ceilings)
        return controller

    def set_ceilings(self, ceilings: list[int]) -> None:
        if len(ceilings) != 2 or min(ceilings) <= 0:
            raise ValueError("Need positive batch ceilings for both players")
        if list(ceilings) == self.ceilings and all(
            size <= ceiling for size, ceiling in zip(self.batches, ceilings)
        ):
            return
        self.ceilings = list(ceilings)
        self.batches = [min(size, ceiling) for size, ceiling in zip(self.batches, ceilings)]
        self.previous_sizes = [None, None]
        self.previous_rates = [None, None]
        self.samples = [[], []]
        self.cooldown = [2, 2]

    def raise_minimum(self, minimum: int) -> None:
        if minimum <= 0:
            raise ValueError("Minimum batch must be positive")
        for seat in (0, 1):
            desired = min(max(self.batches[seat], minimum), self.ceilings[seat])
            if desired == self.batches[seat]:
                continue
            self.batches[seat] = desired
            self.previous_sizes[seat] = None
            self.previous_rates[seat] = None
            self.samples[seat] = []
            self.cooldown[seat] = 2

    def effective_batches(self, roots: tuple[int, int]) -> tuple[int, int]:
        return tuple(min(batch, count) for batch, count in zip(self.batches, roots))

    def observe(self, roots: tuple[int, int], batch_metrics: list[list[dict]],
                seconds: list[float], edges: list[int]) -> list[dict]:
        self.completed += 1
        events = []
        for seat in (0, 1):
            if not batch_metrics[seat] or edges[seat] <= 0:
                continue
            record = {
                "memory": [(sample["base_bytes"], sample["peak_bytes"], sample["roots"])
                           for sample in batch_metrics[seat]],
                "rate": seconds[seat] / edges[seat],
            }
            self.samples[seat].append(record)
            self.samples[seat] = self.samples[seat][-self.window:]
        if self.completed % self.window:
            return events
        for seat in (0, 1):
            history = self.samples[seat]
            if len(history) < self.window:
                continue
            current_rate = median(item["rate"] for item in history)
            old_size = self.previous_sizes[seat]
            old_rate = self.previous_rates[seat]
            if old_size is not None:
                if old_rate is not None and current_rate > old_rate * 1.05:
                    events.append({"seat": seat, "event": "revert", "from": self.batches[seat],
                                   "to": old_size})
                    self.batches[seat] = min(old_size, self.ceilings[seat])
                    self.cooldown[seat] = 2
                self.previous_sizes[seat] = None
                self.previous_rates[seat] = None
                self.samples[seat] = []
                continue
            if self.cooldown[seat]:
                self.cooldown[seat] -= 1
                continue
            current = self.batches[seat]
            for candidate in _candidates(current, min(roots[seat], self.ceilings[seat])):
                projected = max(
                    base + 1.2 * max(0, peak - base) * candidate / max(1, batch_roots)
                    for item in history for base, peak, batch_roots in item["memory"]
                )
                if projected <= self.memory_fraction * self.total_memory:
                    self.previous_sizes[seat] = current
                    self.previous_rates[seat] = current_rate
                    self.batches[seat] = candidate
                    self.samples[seat] = []
                    events.append({"seat": seat, "event": "increase", "from": current,
                                   "to": candidate, "projected_bytes": projected})
                    break
        return events
