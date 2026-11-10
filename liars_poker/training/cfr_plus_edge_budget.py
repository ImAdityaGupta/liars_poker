"""Allocate balanced traversal roots against an intended own-edge budget."""

from __future__ import annotations

import json
import math


def initial_state(nominal_k: int) -> dict:
    return {"nominal_k": nominal_k, "observations": 0, "updates": 0,
            "block_edges": 0, "block_iterations": 0, "last_mean_edges": None,
            "last_iteration_edges": None, "limits": [], "last_roots": [0, 0]}


def allocated_roots(config: dict, progress: dict) -> tuple[int, int]:
    state = progress.setdefault("edge_controller", initial_state(config["k_start"]))
    nominal = min(state["nominal_k"], config["edge_max_k"])
    if "root_weights" in config:
        weights = config["root_weights"]
        if len(weights) != 2 or any(not math.isfinite(value) or value <= 0 for value in weights):
            raise ValueError("Need two positive finite root weights")
        if nominal < 2:
            raise ValueError("Total root budget must fit both players")
        first = max(1, min(nominal - 1, round(nominal * weights[0] / sum(weights))))
        counts = [first, nominal - first]
        capacity = config["regret_buffer_capacity"] * config["edge_record_fraction"]
        limits = []
        for seat, rate in enumerate(progress["regret_records_per_root"]):
            if rate > 0:
                maximum = math.floor(capacity / rate)
                if maximum < 1:
                    raise RuntimeError("Regret safety bound cannot fit one root")
                if counts[seat] > maximum:
                    counts[seat] = maximum
                    limits.append(f"regret_rows_p{seat + 1}")
        state["limits"] = limits
        state["last_roots"] = counts
        return tuple(counts)
    if config.get("edge_total_roots"):
        first = max(1, round(nominal / 5))
        capacity = config["regret_buffer_capacity"] * config["edge_record_fraction"]
        limits = []
        for seat, rate in enumerate(progress["regret_records_per_root"]):
            if rate > 0:
                maximum = math.floor(capacity / rate / (1 if seat == 0 else 4))
                if maximum < 1:
                    raise RuntimeError("Regret safety bound cannot fit one balanced root group")
                if first > maximum:
                    first = maximum
                    limits.append(f"regret_rows_p{seat + 1}")
        state["limits"] = limits
        state["last_roots"] = [first, 4 * first]
        return first, 4 * first
    wanted = (max(64, round(0.6 * nominal / 64) * 64),
              max(64, round(2.4 * nominal / 64) * 64))
    counts = []
    limits = ["max_k"] if state["nominal_k"] >= config["edge_max_k"] else []
    capacity = config["regret_buffer_capacity"] * config["edge_record_fraction"]
    for seat, (count, rate) in enumerate(zip(wanted, progress["regret_records_per_root"])):
        if rate > 0:
            cap = math.floor(capacity / rate / 64) * 64
            if cap < 64:
                raise RuntimeError("Regret safety bound cannot fit the minimum root block")
            if count > cap:
                limits.append(f"regret_rows_p{seat + 1}")
                count = cap
        counts.append(count)
    state["limits"] = limits
    state["last_roots"] = counts
    return tuple(counts)


def target_edges(config: dict, control_path=None) -> int:
    target = config["edge_target"]
    if control_path is not None and control_path.exists():
        target = json.loads(control_path.read_text())["edge_target"]
    if isinstance(target, bool) or not isinstance(target, int) or target <= 0:
        raise ValueError("Edge target must be a positive integer")
    return target


def observe(config: dict, progress: dict, edges: int, target=None) -> None:
    state = progress["edge_controller"]
    target = config["edge_target"] if target is None else target
    state["target_edges"] = target
    state["last_iteration_edges"] = edges
    state["block_edges"] += edges
    state["block_iterations"] += 1
    state["observations"] += 1
    interval = config.get("edge_control_interval", 10 if state["updates"] == 0 else 50)
    if state["block_iterations"] < interval:
        return
    mean = state["block_edges"] / state["block_iterations"]
    state["last_mean_edges"] = mean
    bound = 1.5 if config.get("edge_total_roots") else 1.2
    factor = min(bound, max(1 / bound if config.get("edge_total_roots") else 0.8, target / max(1, mean)))
    quantum = 1 if "root_weights" in config else 5 if config.get("edge_total_roots") else 64
    minimum = 2 if "root_weights" in config else quantum
    state["nominal_k"] = min(config["edge_max_k"], max(minimum, round(state["nominal_k"] * factor / quantum) * quantum))
    state["updates"] += 1
    state["block_edges"] = 0
    state["block_iterations"] = 0
