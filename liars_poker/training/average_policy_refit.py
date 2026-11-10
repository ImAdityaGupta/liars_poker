"""Frozen-reservoir O4 average-policy refitting shared across game sizes."""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time

import torch

from liars_poker.algo.deep_cfr import DeviceReservoirBuffer
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.serialization import save_policy


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def freeze_input(trainer: DeepCFRPlusTrainer, path: Path, progress: dict) -> None:
    state = {
        "spec": json.loads(trainer.spec.to_json()),
        "strategy_hidden_sizes": list(trainer.strategy_hidden_sizes),
        "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60.0,
        "strategy_nets": [net.state_dict() for net in trainer.strategy_nets],
        "strategy_optimizers": [opt.state_dict() for opt in trainer.strategy_optimizers],
        "strategy_buffers": [buffer.state_dict() for buffer in trainer.strategy_buffers],
        "claim_probability_features": trainer.encoder.claim_probability_features,
        "cumulative_sampled_claim_edges": progress.get("cumulative_sampled_claim_edges"),
        "cumulative_roots": progress.get("cumulative_roots"),
    }
    torch.save(state, path)


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(value, sort_keys=True) + "\n")
        file.flush()


def publish_online(trainer: DeepCFRPlusTrainer, directory: Path, progress: dict) -> None:
    final = directory / "online_policy"
    ready = directory / "ONLINE_READY.json"
    if ready.exists():
        return
    tmp = directory / "online_policy.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    if not final.exists():
        save_policy(trainer.average_policy(), str(tmp))
        os.replace(tmp, final)
    atomic_json(ready, {
        "snapshot": directory.name, "policy_kind": "online",
        "policy_dir": str(final), "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "utc": utc(),
    })


def publish_current(trainer: DeepCFRPlusTrainer, directory: Path, progress: dict) -> None:
    ready = directory / "CURRENT_READY.json"
    if ready.exists():
        return
    final = directory / "current_policy"
    if not final.exists():
        tmp = directory / "current_policy.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        policy = NeuralRegretMatchingPolicy.from_models(
            trainer.spec, trainer.regret_nets,
            hidden_sizes=trainer.regret_hidden_sizes, device="cpu")
        save_policy(policy, str(tmp))
        os.replace(tmp, final)
    atomic_json(ready, {"snapshot": directory.name, "policy_kind": "current",
                        "policy_dir": str(final), "iteration": trainer.iteration,
                        "measured_training_min": progress["measured_training_s"] / 60,
                        "utc": utc()})


def _validated_strategy_buffers(states: list[dict]) -> list[dict]:
    validated = []
    for player, original in enumerate(states, start=1):
        state = dict(original)
        features = state["features"]
        targets = state["targets"]
        masks = state["legal_masks"]
        weights = state["weights"]
        if not torch.isfinite(weights).all().item():
            raise FloatingPointError(f"Non-finite strategy targets/weights in player {player} buffer")
        good_features = torch.isfinite(features).all(dim=1)
        bad_count = int((~good_features).sum().item())
        if bad_count:
            print(f"[fit] excluding {bad_count} replay rows with non-finite features for p{player}",
                  flush=True)
            for key in ("features", "targets", "legal_masks", "weights"):
                state[key] = state[key][good_features]
            state["size"] = int(good_features.sum().item())
        if state["size"] == 0:
            raise FloatingPointError(f"No valid strategy replay rows for player {player}")
        if not state["legal_masks"].any(dim=1).all().item():
            raise ValueError(f"Strategy replay has a row with no legal actions for player {player}")
        legal_targets = state["targets"].masked_fill(~state["legal_masks"], 0.0)
        if not torch.isfinite(legal_targets).all().item() or (legal_targets < 0).any().item():
            raise ValueError(f"Invalid legal strategy target for player {player}")
        target_mass = legal_targets.sum(dim=1, keepdim=True)
        if (target_mass <= 0).any().item():
            raise ValueError(f"Strategy target has no legal probability mass for player {player}")
        state["targets"] = legal_targets / target_mass
        validated.append(state)
    return validated


def _require_finite_model(model: torch.nn.Module, label: str) -> None:
    if any(not torch.isfinite(parameter).all().item() for parameter in model.parameters()):
        raise FloatingPointError(f"Non-finite parameters in {label}; refusing to publish policy")


def _require_finite_optimizer(optimizer: torch.optim.Optimizer, label: str) -> None:
    for state in optimizer.state.values():
        for value in state.values():
            if torch.is_tensor(value) and value.is_floating_point():
                if not torch.isfinite(value).all().item():
                    raise FloatingPointError(f"Non-finite optimizer state in {label}")


def fit_one(input_path: Path, steps: int, batch_size: int, threads: int,
            device: str = "cpu") -> None:
    torch.set_num_threads(threads)
    directory = input_path.parent
    ready_path = directory / "READY.json"
    if ready_path.exists():
        input_path.unlink(missing_ok=True)
        return
    start = time.perf_counter()
    state = torch.load(input_path, map_location="cpu", weights_only=False)
    spec_dict = dict(state["spec"])
    spec_dict["claim_kinds"] = tuple(spec_dict["claim_kinds"])
    spec = GameSpec(**spec_dict)
    policy = NeuralPolicy(spec, hidden_sizes=tuple(state.get("strategy_hidden_sizes", (256, 256))), device=device,
                          claim_probability_features=bool(state.get("claim_probability_features", False)))
    models = (policy.model_p1, policy.model_p2)
    for model, weights in zip(models, state["strategy_nets"]):
        model.load_state_dict(weights)
    optimizers = [torch.optim.Adam(m.parameters(), lr=1e-3) for m in models]
    for opt, saved in zip(optimizers, state["strategy_optimizers"]):
        opt.load_state_dict(saved)
    for player, (model, opt) in enumerate(zip(models, optimizers), start=1):
        _require_finite_model(model, f"checkpoint strategy player {player}")
        _require_finite_optimizer(opt, f"checkpoint strategy player {player}")
    buffers = [DeviceReservoirBuffer.from_state_dict(b, device="cpu")
               for b in _validated_strategy_buffers(state["strategy_buffers"])]
    fit_seed = 17031 + int(directory.name[:-1])
    torch.manual_seed(fit_seed)
    for pid, (model, opt, buffer) in enumerate(zip(models, optimizers, buffers)):
        initial_model = copy.deepcopy(model.state_dict())
        initial_optimizer = copy.deepcopy(opt.state_dict())
        completed = False
        for attempt, max_lr in enumerate((1e-3, 1e-4), start=1):
            if attempt > 1:
                model.load_state_dict(initial_model)
                opt.load_state_dict(initial_optimizer)
                torch.manual_seed(fit_seed + 1000 * (pid + 1) + attempt)
                print(f"[fit] retrying {directory.name} p{pid+1} from frozen start "
                      f"with max_lr={max_lr:.1e}", flush=True)
            model.train()
            try:
                for step in range(steps):
                    fraction = step / max(steps - 1, 1)
                    lr = 1e-5 + 0.5 * (max_lr - 1e-5) * (1 + math.cos(math.pi * fraction))
                    for group in opt.param_groups:
                        group["lr"] = lr
                    x, y, mask, weight = buffer.sample(batch_size)
                    x = policy.encoder.extend_torch(x.to(device))
                    y, mask, weight = y.to(device), mask.to(device), weight.to(device)
                    weight = weight / weight.mean().clamp_min(1e-8)
                    logits = model(x).masked_fill(~mask, -1e9)
                    per_sample = -(y * torch.log_softmax(logits, dim=1)).sum(dim=1)
                    loss = (per_sample * weight).mean()
                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(
                            f"Non-finite O4 loss for player {pid + 1} at step {step + 1}; "
                            f"finite_logits={torch.isfinite(logits).all().item()} "
                            f"finite_targets={torch.isfinite(y).all().item()} "
                            f"finite_weights={torch.isfinite(weight).all().item()}"
                        )
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if not torch.isfinite(grad_norm).item():
                        gradients = [parameter.grad for parameter in model.parameters()
                                     if parameter.grad is not None]
                        bad_entries = sum(int((~torch.isfinite(gradient)).sum().item())
                                          for gradient in gradients)
                        raise FloatingPointError(
                            f"Non-finite O4 gradient for player {pid + 1} at step {step + 1}; "
                            f"loss={loss.item():.6g} bad_gradient_entries={bad_entries} "
                            f"max_normalized_weight={weight.max().item():.6g}"
                        )
                    opt.step()
                    if (step + 1) % 100 == 0:
                        _require_finite_model(model, f"O4 player {pid + 1} step {step + 1}")
                        _require_finite_optimizer(
                            opt, f"O4 optimizer player {pid + 1} step {step + 1}"
                        )
                    if (step + 1) % max(steps // 5, 1) == 0:
                        print(f"[fit] {directory.parent.parent.name} {directory.name} "
                              f"p{pid+1} {step+1}/{steps} loss={loss.item():.6g} "
                              f"grad_norm={grad_norm.item():.4g}", flush=True)
                model.eval()
                _require_finite_model(model, f"O4 player {pid + 1}")
                completed = True
                break
            except FloatingPointError as exc:
                if attempt == 2:
                    raise FloatingPointError(
                        f"O4 player {pid + 1} remained unstable after lower-LR retry: {exc}"
                    ) from exc
                print(f"[fit] unstable O4 attempt for p{pid+1}; rolling back: {exc}", flush=True)
        if not completed:
            raise RuntimeError(f"O4 fit did not complete for player {pid + 1}")
    final = directory / "average_policy"
    tmp = directory / "average_policy.tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    if final.exists():
        shutil.rmtree(final)
    save_policy(policy.eval(), str(tmp))
    os.replace(tmp, final)
    atomic_json(ready_path, {
        "spec": spec.to_dict(),
        "snapshot": directory.name, "policy_kind": "o4",
        "iteration": state["iteration"],
        "measured_training_min": state["measured_training_min"],
        "policy_dir": str(final), "fit_steps_per_player": steps,
        "fit_batch_size": batch_size, "fit_seed": fit_seed,
        "fit_s": time.perf_counter() - start, "utc": utc(),
        "cumulative_sampled_claim_edges": state.get("cumulative_sampled_claim_edges"),
        "cumulative_roots": state.get("cumulative_roots"),
    })
    backing = input_path.resolve()
    input_path.unlink()
    if backing != input_path and backing.is_file():
        backing.unlink()
    print(f"[ready] {directory.parent.parent.name} {directory.name} "
          f"fit_s={time.perf_counter()-start:.1f}", flush=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=16384)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    options = parser.parse_args()
    if min(options.steps, options.batch_size, options.threads) < 1:
        parser.error("Fit steps, batch size and threads must be positive")
    fit_one(options.input, options.steps, options.batch_size, options.threads, options.device)
