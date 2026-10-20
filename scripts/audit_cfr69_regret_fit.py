"""Compare frozen regret fitting at an improving and a stalled 69-claim checkpoint."""

import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.env import rules_for_spec
from run_cfr_plus_69_sparse_adaptive import install_q, root_counts


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, data: dict) -> None:
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(data) + "\n")
        output.flush()


def fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_source(source: Path, output: Path):
    checkpoint = source / "latest_checkpoint.pt.zst"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    staged = output / "audit_source.pt"
    if staged.exists():
        raise FileExistsError(staged)
    try:
        subprocess.run(["zstd", "-q", "-d", "-f", str(checkpoint), "-o", str(staged)], check=True)
        saved = torch.load(staged, map_location="cpu", weights_only=False)
        source_config = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["settings"]
        progress = saved["experiment_progress"]
        original_models = [copy.deepcopy(model) for model in saved["regret_nets"]]
        original_optimizers = [copy.deepcopy(optimizer) for optimizer in saved["regret_optimizers"]]
        trainer = DeepCFRPlusTrainer.load_checkpoint(staged, device="cuda")

        actions = len(rules_for_spec(trainer.spec).claims) + 1
        input_dim = 2 * trainer.spec.ranks + actions - 1
        fitter_state = saved["action_value_fitter"]
        fitter = ActionValueFitter(input_dim, actions, hidden_size=fitter_state.get("hidden_size", 256))
        fitter.load_state_dict(fitter_state)
        install_q(trainer, fitter, output)
        trainer.use_strategy_network = False
        trainer._action_value_records = None
        trainer.iteration += 1
        trainer._gpu_traverser = GPUDeepCFRPlusTraverser(trainer)
        roots = tuple(int(value) for value in root_counts(trainer.iteration - 1, source_config, progress))
        batches = progress.get("traversal_batch_controller", {}).get("batches", [128, 128])
        metadata = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": fingerprint(checkpoint),
            "iteration": int(saved["iteration"]),
            "cumulative_sampled_claim_edges": int(progress.get("cumulative_sampled_claim_edges", 0)),
            "roots_by_player": roots,
            "batch_by_player": batches,
            "source_regret_lr": [optimizer["param_groups"][0]["lr"] for optimizer in original_optimizers],
            "q_ready": fitter.ready,
            "regret_record_weighting": trainer.regret_record_weighting,
            "regret_target_mode": trainer.regret_target_mode,
        }
        del saved
        return trainer, original_models, original_optimizers, metadata
    finally:
        staged.unlink(missing_ok=True)


def restore_regret(trainer, player: int, models, optimizers) -> None:
    trainer.regret_nets[player].load_state_dict(models[player])
    trainer.regret_nets[player].eval()
    trainer.regret_optimizers[player].load_state_dict(optimizers[player])
    trainer.regret_fit_learning_rate = None
    for group in trainer.regret_optimizers[player].param_groups:
        group["lr"] = 3e-4


def collect(trainer, player: int, buffer, roots: int, batch: int) -> dict:
    original = trainer.regret_buffers[player]
    trainer.regret_buffers[player] = buffer
    buffer.clear()
    started = time.perf_counter()
    edges = 0
    try:
        remaining = roots
        while remaining:
            size = min(batch, remaining)
            result = trainer._gpu_traverser.run_traversals(player, size)
            edges += int(result["sampled_claim_edges"])
            remaining -= size
        trainer._aggregate_regret_targets(buffer, clip_result=True)
        torch.cuda.synchronize()
    finally:
        trainer.regret_buffers[player] = original
    if not buffer.size or buffer.seen != buffer.size:
        raise RuntimeError("Empty or overwritten regret dataset")
    return {"rows": buffer.size, "sampled_claim_edges": edges,
            "seconds": time.perf_counter() - started,
            "distinct_infosets": int(buffer.last_group_count)}


def sampled_indices(buffer, limit: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if buffer.size <= limit:
        return torch.arange(buffer.size, device=buffer.device)
    return torch.randperm(buffer.size, generator=generator)[:limit].to(buffer.device)


def evaluate(trainer, model, buffer, indices: torch.Tensor) -> dict:
    total_loss = total_tv = total_sign = total_weight = total_legal = 0.0
    with torch.inference_mode():
        for chunk in indices.split(4096):
            features = buffer.features.index_select(0, chunk)
            targets = buffer.targets.index_select(0, chunk)
            mask = buffer.legal_masks.index_select(0, chunk)
            weights = buffer.weights.index_select(0, chunk)
            with trainer._inference_autocast():
                prediction = trainer._forward(model, features)
            prediction = prediction.float()
            mask_float = mask.float()
            per_row = (((prediction - targets).square() * mask_float).sum(dim=1)
                       / mask_float.sum(dim=1).clamp_min(1.0))
            predicted_policy = trainer._regret_matching_tensor(prediction, mask_float)
            target_policy = trainer._regret_matching_tensor(targets, mask_float)
            tv = 0.5 * (predicted_policy - target_policy).abs().sum(dim=1)
            total_loss += float((per_row * weights).sum())
            total_tv += float((tv * weights).sum())
            total_weight += float(weights.sum())
            total_sign += float(((((prediction > 0) == (targets > 0)) & mask).sum()))
            total_legal += float(mask.sum())
    return {"mse": total_loss / total_weight, "policy_tv": total_tv / total_weight,
            "positive_regret_sign_accuracy": total_sign / total_legal,
            "evaluated_rows": int(indices.numel())}


def audit_player(trainer, player, models, optimizers, metadata, output,
                 roots_override, max_eval_rows, max_traversal_batch, seed_offset):
    for seat in (0, 1):
        restore_regret(trainer, seat, models, optimizers)
    roots = roots_override or metadata["roots_by_player"][player]
    batch = min(int(metadata["batch_by_player"][player]), roots, max_traversal_batch)
    training = trainer.regret_buffers[player]
    validation = trainer.regret_buffers[1 - player]
    a = collect(trainer, player, training, roots, batch)
    b = collect(trainer, player, validation, roots, batch)
    a_indices = sampled_indices(training, max_eval_rows, 451 + player + seed_offset)
    b_indices = sampled_indices(validation, max_eval_rows, 742 + player + seed_offset)
    common = {"context": metadata["context"], "player": player,
              "roots": roots, "batch": batch, "seed_offset": seed_offset,
              "A": a, "B": b}
    append_jsonl(output, {**common, "variant": "old", "step": 0,
                          "train": evaluate(trainer, trainer.regret_nets[player], training, a_indices),
                          "held_out": evaluate(trainer, trainer.regret_nets[player], validation, b_indices)})
    for label, steps, batch_size in (("production", 120, 4096),
                                     ("more_steps", 480, 4096),
                                     ("larger_batch", 120, 16384)):
        restore_regret(trainer, player, models, optimizers)
        trainer.regret_batch_size = batch_size
        trainer.rng.seed(99173 + player + seed_offset)
        elapsed = 0.0
        completed = 0
        milestones = sorted({24, 60, 120, steps})
        for milestone in milestones:
            if milestone > steps:
                continue
            started = time.perf_counter()
            trainer._train_model(trainer.regret_nets[player], trainer.regret_optimizers[player],
                                 training, milestone - completed, strategy_loss=False)
            torch.cuda.synchronize()
            elapsed += time.perf_counter() - started
            completed = milestone
            row = {**common, "variant": label, "step": milestone,
                   "batch_size": batch_size, "row_draws": milestone * batch_size,
                   "fit_seconds": elapsed,
                   "train": evaluate(trainer, trainer.regret_nets[player], training, a_indices),
                   "held_out": evaluate(trainer, trainer.regret_nets[player], validation, b_indices)}
            append_jsonl(output, row)
            print(json.dumps({"context": metadata["context"], "player": player,
                              "variant": label, "step": milestone,
                              "held_out_mse": row["held_out"]["mse"],
                              "held_out_policy_tv": row["held_out"]["policy_tv"]}), flush=True)
    restore_regret(trainer, player, models, optimizers)
    training.clear()
    validation.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--early", type=Path, required=True)
    parser.add_argument("--late", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots-override", type=int)
    parser.add_argument("--max-eval-rows", type=int, default=30000)
    parser.add_argument("--max-traversal-batch", type=int, default=512)
    parser.add_argument("--seed-offset", type=int, default=0)
    args = parser.parse_args()
    if args.roots_override is not None and args.roots_override <= 0:
        parser.error("roots override must be positive")
    if args.max_traversal_batch <= 0:
        parser.error("maximum traversal batch must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    for context, source in (("early", args.early), ("late", args.late)):
        print(f"[load] {context}: {source}", flush=True)
        trainer, models, optimizers, metadata = load_source(source, args.output)
        metadata["context"] = context
        metadata["seed_offset"] = args.seed_offset
        trainer.rng.seed(1701 + args.seed_offset + (0 if context == "early" else 100000))
        torch.manual_seed(1701 + args.seed_offset + (0 if context == "early" else 100000))
        torch.cuda.manual_seed_all(1701 + args.seed_offset + (0 if context == "early" else 100000))
        write_json(args.output / f"{context}_source.json", metadata)
        for player in (0, 1):
            audit_player(trainer, player, models, optimizers, metadata,
                         args.output / "fit_metrics.jsonl", args.roots_override,
                         args.max_eval_rows, args.max_traversal_batch,
                         args.seed_offset)
        trainer._gpu_traverser = None
        del trainer, models, optimizers
        gc.collect()
        torch.cuda.empty_cache()
    print("[done] frozen fitting audit complete", flush=True)


if __name__ == "__main__":
    main()
