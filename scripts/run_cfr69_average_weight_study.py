#!/usr/bin/env python3
"""Frozen 69-claim O4 weighting study: prepare, fit, evaluate, report."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import NormalDist
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.core import GameSpec
from liars_poker.env import rules_for_spec
from liars_poker.infoset import CALL
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import load_policy, save_policy
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    _require_finite_model,
    _require_finite_optimizer,
    _validated_strategy_buffers,
    atomic_json,
    utc,
)

ARMS = ("W", "P", "U")
MILESTONES = (1000, 2000, 5000)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source(path: Path, output: Path) -> dict:
    if path.suffix == ".zst":
        staged = output / "source_decompressed.pt"
        if staged.exists():
            raise FileExistsError(f"Remove the incomplete temporary file first: {staged}")
        try:
            subprocess.run(["zstd", "-q", "-d", "-f", str(path), "-o", str(staged)], check=True)
            return torch.load(staged, map_location="cpu", weights_only=False)
        finally:
            staged.unlink(missing_ok=True)
    if path.suffix == ".gz":
        with gzip.open(path, "rb") as source:
            return torch.load(source, map_location="cpu", weights_only=False)
    return torch.load(path, map_location="cpu", weights_only=False)


def weight_audit(buffer: dict, rank_count: int) -> dict:
    count = int(buffer["size"])
    weights = torch.as_tensor(buffer["weights"][:count], dtype=torch.float64)
    if count == 0 or not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Strategy weights must be finite, nonnegative, and have positive mass")
    total = weights.sum().item()
    squares = weights.square().sum().item()
    sorted_weights = torch.sort(weights, descending=True).values
    result = {
        "rows": count,
        "seen": int(buffer["seen"]),
        "capacity": int(buffer["capacity"]),
        "total": total,
        "mean": total / count,
        "maximum": float(sorted_weights[0]),
        "effective_rows": total * total / squares,
        "effective_fraction": total * total / squares / count,
        "quantiles": {str(q): float(torch.quantile(weights, q)) for q in (0.0, 0.5, 0.9, 0.99, 0.999, 1.0)},
        "top_mass": {str(fraction): float(sorted_weights[:max(1, math.ceil(count * fraction))].sum() / total)
                     for fraction in (0.0001, 0.001, 0.01)},
        "depth": {},
    }
    depth_counts = np.zeros(buffer["features"].shape[1] - rank_count + 1, dtype=np.int64)
    depth_weights = np.zeros_like(depth_counts, dtype=np.float64)
    for start in range(0, count, 250_000):
        stop = min(start + 250_000, count)
        history = buffer["features"][start:stop, rank_count:]
        depth = (history > 0).sum(dim=1).cpu().numpy()
        depth_counts += np.bincount(depth, minlength=len(depth_counts))
        depth_weights += np.bincount(depth, weights=weights[start:stop].numpy(), minlength=len(depth_weights))
    result["depth"] = {str(index): {"rows": int(rows), "weight_mass": float(depth_weights[index] / total)}
                       for index, rows in enumerate(depth_counts) if rows}
    return result


def prepare(source: Path, output: Path) -> None:
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    frozen_path = output / "frozen_input.pt"
    if frozen_path.exists() or (output / "manifest.json").exists():
        raise FileExistsError(f"Study already prepared in {output}")
    digest = file_hash(source)
    state = load_source(source, output)
    progress = state.get("experiment_progress", {})
    config = state.get("config", {})
    iteration = int(state["iteration"])
    if iteration != 30_000 or len(state.get("strategy_buffers", [])) != 2:
        raise ValueError(f"Expected the two-player iteration-30000 source, got {iteration}")
    if not config.get("use_strategy_network", True):
        raise ValueError("Source has no neural strategy network")
    buffers = _validated_strategy_buffers(state["strategy_buffers"])
    for player, buffer in enumerate(buffers, start=1):
        if int(buffer["size"]) < 1:
            raise ValueError(f"Empty player {player} strategy reservoir")
    spec = dict(state["spec"])
    spec["claim_kinds"] = tuple(spec["claim_kinds"])
    game = GameSpec(**spec)
    if len(rules_for_spec(game).claims) != 69:
        raise ValueError("Source is not the 69-claim game")
    frozen = {
        "spec": spec,
        "strategy_hidden_sizes": tuple(config["strategy_hidden_sizes"]),
        "claim_probability_features": bool(config.get("claim_probability_features", False)),
        "iteration": iteration,
        "strategy_nets": state["strategy_nets"],
        "strategy_optimizers": state["strategy_optimizers"],
        "strategy_buffers": buffers,
    }
    audit = [weight_audit(buffer, game.ranks) for buffer in buffers]
    staged = output / "frozen_input.pt.tmp"
    try:
        torch.save(frozen, staged)
        os.replace(staged, frozen_path)
    finally:
        staged.unlink(missing_ok=True)
    atomic_json(output / "manifest.json", {
        "source": str(source), "source_sha256": digest, "iteration": iteration,
        "source_progress": {key: progress.get(key) for key in ("measured_training_s", "cumulative_sampled_claim_edges", "cumulative_roots")},
        "source_config": {key: config.get(key) for key in ("strategy_weighting", "strategy_reservoir_sampler", "strategy_replay_device")},
        "reservoirs": audit, "prepared_utc": utc(),
    })
    print(json.dumps({"prepared": str(frozen_path), "rows": [item["rows"] for item in audit]}), flush=True)


def sample_indices(weights: torch.Tensor, batch_size: int, arm: str,
                   cumulative: torch.Tensor | None = None) -> torch.Tensor:
    if arm == "P":
        if cumulative is None or cumulative[-1] <= 0:
            raise ValueError("Proportional sampling needs positive cumulative weights")
        draws = torch.rand(batch_size, dtype=torch.float64) * cumulative[-1]
        return torch.searchsorted(cumulative, draws, right=True).clamp_max(len(weights) - 1)
    return torch.randint(len(weights), (batch_size,))


def minibatch_loss(per_row: torch.Tensor, weights: torch.Tensor, arm: str,
                   global_mean: float | None = None) -> torch.Tensor:
    if arm == "W":
        return (per_row * (weights / weights.mean().clamp_min(1e-8))).mean()
    if arm == "G":
        if global_mean is None or global_mean <= 0:
            raise ValueError("A positive full-buffer mean is required")
        return (per_row * (weights / global_mean)).mean()
    if arm in ("P", "U"):
        return per_row.mean()
    raise ValueError(f"Unknown arm {arm}")


def cosine_lr(step: int, steps: int, peak_lr: float, end_lr: float) -> float:
    fraction = (step - 1) / max(steps - 1, 1)
    return end_lr + 0.5 * (peak_lr - end_lr) * (1 + math.cos(math.pi * fraction))


def audit_loss(model: torch.nn.Module, policy: NeuralPolicy, buffer: dict,
               indices: torch.Tensor, device: str) -> dict:
    weighted_total = 0.0
    unit_total = 0.0
    weight_total = 0.0
    model.eval()
    with torch.inference_mode():
        for selected in indices.split(4096):
            features = policy.encoder.extend_torch(buffer["features"].index_select(0, selected).to(device))
            targets = buffer["targets"].index_select(0, selected).to(device)
            masks = buffer["legal_masks"].index_select(0, selected).to(device)
            weights = buffer["weights"].index_select(0, selected).to(device)
            logits = model(features).masked_fill(~masks, -1e9)
            losses = -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1)
            weighted_total += (losses * weights).sum().item()
            unit_total += losses.sum().item()
            weight_total += weights.sum().item()
    model.train()
    return {"weighted_ce": weighted_total / weight_total,
            "unit_ce": unit_total / len(indices), "rows": len(indices)}


def fit(output: Path, device: str, steps: int, batch_size: int, arms: tuple[str, ...],
        threads: int, peak_lr: float = 1e-3, end_lr: float = 1e-5) -> None:
    torch.set_num_threads(threads)
    state = torch.load(output / "frozen_input.pt", map_location="cpu", weights_only=False)
    spec_dict = dict(state["spec"])
    spec_dict["claim_kinds"] = tuple(spec_dict["claim_kinds"])
    spec = GameSpec(**spec_dict)
    for arm in arms:
        destination = output / "fits" / arm
        if (destination / "READY.json").exists():
            print(f"[fit] {arm} already complete", flush=True)
            continue
        if destination.exists():
            raise FileExistsError(f"Incomplete arm output: {destination}")
        destination.mkdir(parents=True)
        torch.manual_seed(47017)
        policy = NeuralPolicy(spec, hidden_sizes=tuple(state["strategy_hidden_sizes"]),
                              claim_probability_features=state["claim_probability_features"], device=device)
        models = (policy.model_p1, policy.model_p2)
        optimizers = [torch.optim.Adam(model.parameters(), lr=1e-3) for model in models]
        for model, saved in zip(models, state["strategy_nets"]):
            model.load_state_dict(saved)
        for optimizer, saved in zip(optimizers, state["strategy_optimizers"]):
            optimizer.load_state_dict(saved)
        for player, (model, optimizer) in enumerate(zip(models, optimizers), start=1):
            _require_finite_model(model, f"source player {player}")
            _require_finite_optimizer(optimizer, f"source player {player}")
        arm_start = time.perf_counter()
        player_one_snapshots = {}
        for player, (model, optimizer, buffer) in enumerate(zip(models, optimizers, state["strategy_buffers"]), start=1):
            weights = torch.as_tensor(buffer["weights"][:buffer["size"]], dtype=torch.float64)
            cumulative = weights.cumsum(0) if arm == "P" else None
            audit_rng = torch.Generator().manual_seed(57123 + player)
            audit_indices = torch.randint(buffer["size"], (min(32768, buffer["size"]),), generator=audit_rng)
            player_start = time.perf_counter()
            clipped_steps = 0
            sampled_ess_total = 0.0
            for step in range(1, steps + 1):
                lr = cosine_lr(step, steps, peak_lr, end_lr)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                indices = sample_indices(weights, batch_size, arm, cumulative)
                features = policy.encoder.extend_torch(buffer["features"].index_select(0, indices).to(device))
                targets = buffer["targets"].index_select(0, indices).to(device)
                masks = buffer["legal_masks"].index_select(0, indices).to(device)
                sampled_weights = buffer["weights"].index_select(0, indices).to(device)
                logits = model(features).masked_fill(~masks, -1e9)
                per_row = -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1)
                loss = minibatch_loss(per_row, sampled_weights, arm)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss for {arm} player {player} step {step}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(gradient):
                    raise FloatingPointError(f"Nonfinite gradient for {arm} player {player} step {step}")
                clipped_steps += int(gradient.item() > 1.0)
                sampled_ess_total += (sampled_weights.sum().square() / sampled_weights.square().sum()).item()
                optimizer.step()
                if step % 100 == 0 or step in MILESTONES or step == steps:
                    _require_finite_model(model, f"{arm} player {player}")
                    _require_finite_optimizer(optimizer, f"{arm} player {player}")
                    interval_steps = step % 100 or 100
                    audit = (audit_loss(model, policy, buffer, audit_indices, device)
                             if step in MILESTONES or step == steps else None)
                    with (destination / "training.jsonl").open("a", encoding="utf-8") as log:
                        log.write(json.dumps({"arm": arm, "player": player, "step": step,
                                              "learning_rate": lr,
                                              "loss": loss.item(), "gradient_norm": gradient.item(),
                                              "clipped_fraction": clipped_steps / interval_steps,
                                              "sampled_weight_ess": sampled_ess_total / interval_steps,
                                              "audit": audit,
                                              "elapsed_s": time.perf_counter() - player_start}) + "\n")
                    clipped_steps = 0
                    sampled_ess_total = 0.0
                if step in MILESTONES or step == steps:
                    if player == 1:
                        player_one_snapshots[step] = {key: value.detach().cpu().clone()
                                                       for key, value in model.state_dict().items()}
                    else:
                        snapshot = destination / f"{step:05d}_policy"
                        final_player_one = {key: value.detach().cpu().clone()
                                            for key, value in models[0].state_dict().items()}
                        models[0].load_state_dict(player_one_snapshots[step])
                        policy.eval()
                        save_policy(policy, str(snapshot))
                        models[0].load_state_dict(final_player_one)
                        model.train()
            del cumulative
            print(f"[fit] {arm} player {player} {steps}/{steps}", flush=True)
        atomic_json(destination / "READY.json", {"arm": arm, "steps_per_player": steps,
                    "batch_size": batch_size, "peak_lr": peak_lr, "end_lr": end_lr,
                    "wall_s": time.perf_counter() - arm_start, "utc": utc()})
        del policy, models, optimizers
        if device == "cuda":
            torch.cuda.empty_cache()


def score_rows(path: Path) -> dict[int, dict]:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[int(row["game"])] = row
            except (ValueError, KeyError, TypeError):
                continue
    return rows


def game_inputs(seed: int, game: int, probabilities: np.ndarray, claim_count: int) -> tuple:
    generator = np.random.default_rng(np.random.SeedSequence([seed, game]))
    hands = generator.choice(len(probabilities), size=2, p=probabilities)
    return hands, generator.random((2, claim_count + 1))


def score_call_game(solver: object, hand: int, seat: int, uniforms: np.ndarray) -> float:
    history = 0
    for decision in range(solver.k + 1):
        actor = history.bit_count() % 2
        reach = solver._reach(history, seat)
        belief = solver.blockers[hand] * reach
        mass = float(belief.sum())
        if mass <= 0:
            raise ValueError("Scoring reached an impossible posterior")
        if actor == seat:
            solver._prefetch(history, hand, seat)
            action = solver._choice(history, hand, seat)
            if action == CALL:
                return solver._win(history, hand, seat, seat, reach) / mass
        else:
            probabilities = solver._probs(history)
            actions = solver._actions(history)
            columns = [0 if action == CALL else action + 1 for action in actions]
            action_mass = belief @ probabilities[:, columns]
            total = float(action_mass.sum())
            choice = min(int(np.searchsorted(np.cumsum(action_mass) / total,
                                             uniforms[decision], side="right")), len(actions) - 1)
            action = actions[choice]
            if action == CALL:
                return solver._win(history, hand, seat, actor,
                                   reach * probabilities[:, 0]) / float(action_mass[choice])
        history |= 1 << action
    raise RuntimeError("Game exceeded the number of legal claims")


def move_policy(policy: NeuralPolicy, device: str) -> None:
    policy.device = torch.device(device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(device)
    if hasattr(policy, "action_encoder"):
        policy.action_features = policy.action_encoder.tensor(device)
    policy.eval()


def interval(values: np.ndarray, *, subtract_one: bool = True) -> dict:
    count = len(values)
    totals = values.sum(axis=1)
    mean = float(totals.mean() - int(subtract_one))
    if count > 1:
        try:
            from scipy.stats import t as student_t

            critical = float(student_t.ppf(0.975, count - 1))
        except ImportError:
            critical = NormalDist().inv_cdf(0.975)
        half = float(critical * totals.std(ddof=1) / np.sqrt(count))
    else:
        half = None
    return {"mean": mean, "low": mean - half if half is not None else None,
            "high": mean + half if half is not None else None, "games_per_seat": count}


def evaluate(output: Path, device: str, games: int, steps: tuple[int, ...], arms: tuple[str, ...],
             seed: int) -> None:
    from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluator requested but unavailable")
    for arm in arms:
        for step in steps:
            policy_path = output / "fits" / arm / f"{step:05d}_policy"
            if not (policy_path / "metadata.json").exists():
                raise FileNotFoundError(policy_path)
            policy, spec = load_policy(policy_path)
            if len(rules_for_spec(spec).claims) != 69:
                raise ValueError("Evaluator expects 69 claims")
            move_policy(policy, device)
            solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000, max_batch_histories=128)
            probabilities = solver.hand_weights / solver.hand_weights.sum()
            directory = output / "evaluations" / arm / f"{step:05d}"
            directory.mkdir(parents=True, exist_ok=True)
            records = directory / "games.jsonl"
            rows = score_rows(records)
            settings = {"seed": seed, "policy_sha256": file_hash(policy_path / "blobs.npz"),
                        "method": "depth1_call_posterior_scoring_v1"}
            settings_path = directory / "settings.json"
            if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
                raise ValueError(f"Evaluator settings changed for {directory}")
            atomic_json(settings_path, settings)
            started = time.perf_counter()
            if records.exists() and records.stat().st_size:
                with records.open("rb+") as saved:
                    saved.seek(-1, os.SEEK_END)
                    if saved.read(1) != b"\n":
                        saved.seek(0, os.SEEK_END)
                        saved.write(b"\n")
            with records.open("a", encoding="utf-8") as log:
                for game in range(games):
                    if game in rows:
                        continue
                    hands, uniforms = game_inputs(seed, game, probabilities, solver.k)
                    scores = [score_call_game(solver, int(hands[seat]), seat, uniforms[seat])
                              for seat in (0, 1)]
                    if not np.isfinite(scores).all():
                        raise FloatingPointError(f"Nonfinite score for {arm} {step} game {game}")
                    row = {"game": game, "first": scores[0], "second": scores[1]}
                    log.write(json.dumps(row) + "\n")
                    rows[game] = row
                    if (game + 1) % 20 == 0:
                        log.flush()
                        result = interval(np.array([[record["first"], record["second"]]
                                                    for _, record in sorted(rows.items())]))
                        atomic_json(directory / "summary.json", {**result, **settings, "arm": arm,
                                    "steps": step, "scoring_s": time.perf_counter() - started, "utc": utc()})
            result = interval(np.array([[record["first"], record["second"]]
                                        for _, record in sorted(rows.items())]))
            atomic_json(directory / "summary.json", {**result, **settings, "arm": arm,
                        "steps": step, "scoring_s": time.perf_counter() - started, "utc": utc()})
            print(f"[eval] {arm} {step} {result}", flush=True)
            del solver, policy
            if device == "cuda":
                torch.cuda.empty_cache()


def report(output: Path) -> None:
    results = []
    for arm in ARMS:
        for step in MILESTONES:
            directory = output / "evaluations" / arm / f"{step:05d}"
            if (directory / "summary.json").exists():
                results.append(json.loads((directory / "summary.json").read_text(encoding="utf-8")))
    paired = []
    for step in MILESTONES:
        reference = score_rows(output / "evaluations" / "W" / f"{step:05d}" / "games.jsonl")
        for arm in ("P", "U"):
            candidate = score_rows(output / "evaluations" / arm / f"{step:05d}" / "games.jsonl")
            common = sorted(reference.keys() & candidate.keys())
            if len(common) < 2:
                continue
            differences = np.array([[candidate[index][seat] - reference[index][seat]
                                     for seat in ("first", "second")] for index in common])
            paired.append({"arm": arm, "reference": "W", "steps": step,
                           **interval(differences, subtract_one=False),
                           "paired_games": len(common)})
    if not results and (output / "results.json").exists():
        saved = json.loads((output / "results.json").read_text(encoding="utf-8"))
        results = saved["scores"]
        paired = saved["paired_differences"]
    fit_times = {}
    audit_rows = []
    for arm in ARMS:
        path = output / "fits" / arm / "training.jsonl"
        if not path.exists():
            continue
        by_player = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            by_player.setdefault(row["player"], {})[row["step"]] = row
            if row.get("audit"):
                audit_rows.append(row)
        for step in MILESTONES:
            if all(step in by_player.get(player, {}) for player in (1, 2)):
                fit_times[(arm, step)] = sum(by_player[player][step]["elapsed_s"] for player in (1, 2))
    for result in results:
        result["fit_s"] = fit_times.get((result["arm"], result["steps"]), result.get("fit_s"))
    atomic_json(output / "results.json", {"scores": results, "paired_differences": paired, "utc": utc()})
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib unavailable; results.json was saved without plots", flush=True)
        print(json.dumps({"scores": results, "paired_differences": paired}, indent=2), flush=True)
        return
    if results:
        colors = {"W": "#0072B2", "P": "#D55E00", "U": "#009E73"}
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), constrained_layout=True)
        for arm in ARMS:
            points = sorted((row for row in results if row["arm"] == arm), key=lambda row: row["steps"])
            for axis, horizontal in ((axes[0], "steps"), (axes[1], "fit_s")):
                selected = [row for row in points if row.get(horizontal) is not None and row["mean"] > 0]
                if selected:
                    axis.errorbar([row[horizontal] for row in selected],
                                  [row["mean"] for row in selected],
                                  yerr=[[row["mean"] - row["low"] for row in selected],
                                        [row["high"] - row["mean"] for row in selected]],
                                  label=arm, color=colors[arm], marker="o", capsize=3)
        axes[0].set_xlabel("O4 optimizer steps per player")
        axes[1].set_xlabel("Summed player fit seconds")
        for axis in axes:
            axis.set_yscale("log")
            axis.set_ylabel("Depth-one CALL discovered exploitability")
            axis.grid(alpha=0.25)
            if axis.has_data():
                axis.legend(title="Arm")
        figure.savefig(output / "exploitability.png", dpi=170)
        plt.close(figure)
    if paired:
        figure, axis = plt.subplots(figsize=(6.5, 4.4), constrained_layout=True)
        for arm in ("P", "U"):
            points = sorted((row for row in paired if row["arm"] == arm), key=lambda row: row["steps"])
            if points:
                axis.errorbar([row["steps"] for row in points], [row["mean"] for row in points],
                              yerr=[[row["mean"] - row["low"] for row in points],
                                    [row["high"] - row["mean"] for row in points]],
                              color={"P": "#D55E00", "U": "#009E73"}[arm],
                              label=f"{arm} minus W", marker="o", capsize=3)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xlabel("O4 optimizer steps per player")
        axis.set_ylabel("Paired discovered exploitability difference")
        axis.grid(alpha=0.25)
        axis.legend()
        figure.savefig(output / "paired_differences.png", dpi=170)
        plt.close(figure)
    if audit_rows:
        figure, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
        for player in (1, 2):
            for column, metric in enumerate(("weighted_ce", "unit_ce")):
                axis = axes[player - 1, column]
                for arm in ARMS:
                    points = sorted((row for row in audit_rows
                                     if row["player"] == player and row["arm"] == arm),
                                    key=lambda row: row["step"])
                    if points:
                        axis.plot([row["step"] for row in points],
                                  [row["audit"][metric] for row in points],
                                  marker="o", color={"W": "#0072B2", "P": "#D55E00", "U": "#009E73"}[arm],
                                  label=arm)
                axis.set_xlabel("O4 optimizer steps")
                axis.set_ylabel(f"Player {player} {metric.replace('_', ' ')}")
                axis.grid(alpha=0.25)
                if axis.has_data():
                    axis.legend(title="Arm")
        figure.savefig(output / "loss_audit.png", dpi=170)
        plt.close(figure)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if len(manifest.get("reservoirs", [])) == 2:
            figure, axes = plt.subplots(2, 1, figsize=(9, 6), constrained_layout=True)
            for player, (axis, reservoir) in enumerate(zip(axes, manifest["reservoirs"]), start=1):
                depths = sorted(map(int, reservoir["depth"]))
                counts = [reservoir["depth"][str(depth)]["rows"] / reservoir["rows"] for depth in depths]
                masses = [reservoir["depth"][str(depth)]["weight_mass"] for depth in depths]
                axis.bar([depth - 0.2 for depth in depths], counts, width=0.4,
                         label="Row fraction", color="#0072B2")
                axis.bar([depth + 0.2 for depth in depths], masses, width=0.4,
                         label="Weight fraction", color="#D55E00")
                axis.set_xticks(depths)
                axis.set_xlabel("Public-history claim count")
                axis.set_ylabel(f"Player {player} fraction")
                axis.grid(axis="y", alpha=0.25)
                axis.legend()
            figure.savefig(output / "weight_by_depth.png", dpi=170)
            plt.close(figure)
    print(json.dumps({"scores": results, "paired_differences": paired}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "fit", "evaluate", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-steps", nargs="+", type=int, default=[5000])
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--peak-lr", type=float, default=1e-3)
    parser.add_argument("--end-lr", type=float, default=1e-5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=417)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.threads, args.games) <= 0:
        parser.error("steps, batch size, threads, and games must be positive")
    if not 0 < args.end_lr <= args.peak_lr:
        parser.error("learning rates must satisfy 0 < end-lr <= peak-lr")
    if args.command == "prepare":
        if args.source is None:
            parser.error("--source is required for prepare")
        prepare(args.source, args.output)
    elif args.command == "fit":
        fit(args.output, args.device, args.steps, args.batch_size, tuple(args.arms), args.threads,
            args.peak_lr, args.end_lr)
    elif args.command == "evaluate":
        evaluate(args.output, args.device, args.games, tuple(args.eval_steps), tuple(args.arms), args.seed)
    else:
        report(args.output)


if __name__ == "__main__":
    main()
