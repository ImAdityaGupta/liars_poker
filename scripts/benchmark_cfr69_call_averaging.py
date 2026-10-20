"""Benchmark exact all-hand CALL values on a frozen CFR+ checkpoint."""

from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import io
import json
from pathlib import Path
import subprocess
import time

import torch

from liars_poker.algo.deep_cfr import _spec_from_dict
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser


class MeasuredCallTraverser(GPUDeepCFRPlusTraverser):
    def __init__(self, trainer, *, inference_row_cap: int, shallow_cache_size: int,
                 hand_samples: int = 0):
        super().__init__(trainer)
        self.inference_row_cap = inference_row_cap
        self.shallow_cache_size = shallow_cache_size
        self.hand_samples = hand_samples
        self.posterior_generator = torch.Generator(device=self.device)
        self.shallow_cache = OrderedDict()
        self.likelihood_stats = {
            "calls": 0,
            "frontier_rows": 0,
            "network_rows": 0,
            "network_batches": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "seconds": 0.0,
        }

    def _all_hand_probabilities(self, actor, histories, last_claim):
        hand_count = self.opponent_hand_counts.shape[0]
        histories_per_batch = max(1, self.inference_row_cap // hand_count)
        output = []
        for start in range(0, len(last_claim), histories_per_batch):
            end = min(start + histories_per_batch, len(last_claim))
            history_features = self.history.features(histories[start:end])
            base = torch.cat((
                self.opponent_hand_counts[None, :, :].expand(end - start, -1, -1),
                history_features[:, None, :].expand(-1, hand_count, -1),
            ), dim=2)
            features = self.encoder.extend_torch(base.reshape(-1, self.encoder.base_input_dim))
            masks = self.legal_masks.index_select(0, last_claim[start:end] + 1)
            _, probabilities = self._regrets_and_strategy(
                actor,
                features,
                masks[:, None, :].expand(-1, hand_count, -1).reshape(-1, self.action_dim),
            )
            output.append(probabilities.reshape(end - start, hand_count, self.action_dim))
            self.likelihood_stats["network_rows"] += (end - start) * hand_count
            self.likelihood_stats["network_batches"] += 1
        return torch.cat(output, dim=0)

    def _all_hand_likelihoods(self, actor, histories, last_claim, sampled_cols):
        hand_count = self.opponent_hand_counts.shape[0]
        histories_per_batch = max(1, self.inference_row_cap // hand_count)
        output = []
        for start in range(0, len(last_claim), histories_per_batch):
            end = min(start + histories_per_batch, len(last_claim))
            probabilities = self._all_hand_probabilities(
                actor, histories[start:end], last_claim[start:end]
            )
            output.append(probabilities.gather(
                2, sampled_cols[start:end, None, None].expand(-1, hand_count, 1)
            ).squeeze(2))
        return torch.cat(output, dim=0)

    def _opponent_action_likelihoods(self, actor, histories, last_claim, sampled_cols):
        start_time = time.perf_counter()
        stats = self.likelihood_stats
        stats["calls"] += 1
        stats["frontier_rows"] += len(sampled_cols)
        if self.shallow_cache_size and histories.numel():
            shallow = self.history.features(histories).sum(dim=1) <= 2
            shallow_indices = shallow.nonzero(as_tuple=False).squeeze(1)
            deep_indices = (~shallow).nonzero(as_tuple=False).squeeze(1)
            output = torch.empty(
                (len(sampled_cols), self.opponent_hand_counts.shape[0]),
                dtype=torch.float32, device=self.device,
            )
            if deep_indices.numel():
                output.index_copy_(0, deep_indices, self._all_hand_likelihoods(
                    actor, histories.index_select(0, deep_indices),
                    last_claim.index_select(0, deep_indices),
                    sampled_cols.index_select(0, deep_indices),
                ))
            if shallow_indices.numel():
                shallow_histories = histories.index_select(0, shallow_indices)
                shallow_last_claim = last_claim.index_select(0, shallow_indices)
                shallow_actions = sampled_cols.index_select(0, shallow_indices)
                packed = shallow_histories[:, None] if histories.ndim == 1 else shallow_histories
                rows = torch.cat((packed, shallow_last_claim[:, None]), dim=1)
                output.index_copy_(0, shallow_indices, self._cached_likelihoods(
                    actor, rows, shallow_actions,
                ))
        else:
            output = self._all_hand_likelihoods(actor, histories, last_claim, sampled_cols)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        stats["seconds"] += time.perf_counter() - start_time
        return output

    def _cached_likelihoods(self, actor, rows, sampled_cols):
        stats = self.likelihood_stats
        unique, inverse = torch.unique(rows, dim=0, return_inverse=True)
        unique_cpu = unique.cpu().tolist()
        keys = [(actor, *row) for row in unique_cpu]
        values = [None] * len(keys)
        missing = []
        for index, key in enumerate(keys):
            cached = self.shallow_cache.get(key)
            if cached is None:
                missing.append(index)
                stats["cache_misses"] += 1
            else:
                values[index] = cached
                self.shallow_cache.move_to_end(key)
                stats["cache_hits"] += 1
        if missing:
            missing_indices = torch.tensor(missing, device=self.device)
            missing_rows = unique.index_select(0, missing_indices)
            missing_probabilities = self._all_hand_probabilities(
                actor,
                missing_rows[:, :-1].squeeze(1)
                if self.history.scalar else missing_rows[:, :-1],
                missing_rows[:, -1],
            )
            for position, index in enumerate(missing):
                values[index] = missing_probabilities[position]
                if len(self.shallow_cache) >= self.shallow_cache_size:
                    self.shallow_cache.popitem(last=False)
                self.shallow_cache[keys[index]] = missing_probabilities[position]
        probabilities = torch.stack(values).index_select(0, inverse)
        return probabilities.gather(
            2, sampled_cols[:, None, None].expand(-1, self.opponent_hand_counts.shape[0], 1)
        ).squeeze(2)

    def _averaged_call_values(self, traverser, caller, last_claim, deal_idx,
                              own_counts, posterior):
        if not self.hand_samples:
            return super()._averaged_call_values(
                traverser, caller, last_claim, deal_idx, own_counts, posterior
            )
        own = self._hand_ids(own_counts.index_select(0, deal_idx))
        sampled_hands = torch.multinomial(
            posterior, self.hand_samples, replacement=True,
            generator=self.posterior_generator,
        )
        truth = self.truth_by_hand[
            last_claim.clamp_min(0)[:, None], own[:, None], sampled_hands
        ].float()
        chance_true = truth.mean(dim=1)
        return (1 - 2 * chance_true) if caller == traverser else (2 * chance_true - 1)


def load_frozen_trainer(checkpoint: Path, q_model: Path) -> DeepCFRPlusTrainer:
    compressed = subprocess.run(
        ["zstd", "-q", "-dc", str(checkpoint)],
        check=True, stdout=subprocess.PIPE,
    ).stdout
    state = torch.load(io.BytesIO(compressed), map_location="cpu", weights_only=False)
    del compressed
    config = dict(state["config"])
    config.update(
        regret_buffer_capacity=512,
        strategy_buffer_capacity=512,
        validation_buffer_capacity=512,
        use_strategy_network=False,
        strategy_train_steps=0,
        device_replay=False,
        call_averaging=False,
        action_value_model_path=str(q_model),
        traverser_action_baseline="learned",
        opponent_action_value_baseline=True,
    )
    trainer = DeepCFRPlusTrainer(_spec_from_dict(state["spec"]), device="cuda", **config)
    for model, weights in zip(trainer.regret_nets, state["regret_nets"]):
        model.load_state_dict(weights)
        model.eval()
    trainer.iteration = int(state["iteration"])
    trainer._action_value_records = []
    del state
    gc.collect()
    return trainer


def benchmark(trainer, *, modes, roots, root_batch_size, row_caps, cache_size, seed,
              opportunities=(), hand_sample_counts=()):
    results = []
    root_values = {}
    sampled_values = {}
    if opportunities or hand_sample_counts:
        configurations = [(mode, row_caps[0], None, 0) for mode in modes]
        configurations.extend(
            ("limited_cached", row_caps[0], count, hand_samples)
            for count in opportunities
            for hand_samples in (0, *hand_sample_counts)
        )
    else:
        configurations = [
            (mode, row_cap, 1 if mode.startswith("first_") else None, 0)
            for mode in modes
            for row_cap in (row_caps if mode != "sampled" else (row_caps[0],))
        ]
    trainer.call_averaging = False
    trainer._action_value_records.clear()
    MeasuredCallTraverser(
        trainer, inference_row_cap=row_caps[0], shallow_cache_size=0,
    ).run_traversals(0, 1, commit_records=False,
                     suffix_repeats=trainer.traverser_suffix_repeats)
    torch.cuda.synchronize()
    trainer._action_value_records.clear()
    for mode, row_cap, opportunity_count, hand_samples in configurations:
            trainer.call_averaging = mode != "sampled"
            traverser = MeasuredCallTraverser(
                trainer, inference_row_cap=row_cap,
                shallow_cache_size=cache_size if mode in {"cached", "first_cached", "limited_cached"} else 0,
                hand_samples=hand_samples,
            )
            for player in (0, 1):
                traverser.call_averaging_max_depth = (
                    (2 * opportunity_count - player)
                    if opportunity_count is not None else None
                )
                torch.manual_seed(seed + player)
                torch.cuda.manual_seed_all(seed + player)
                traverser.posterior_generator.manual_seed(seed + 10000 + player)
                trainer._action_value_records.clear()
                traverser.shallow_cache.clear()
                traverser.likelihood_stats = dict.fromkeys(traverser.likelihood_stats, 0)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                row = {"mode": mode, "row_cap": row_cap, "player": player,
                       "opportunities": opportunity_count, "hand_samples": hand_samples,
                       "roots": roots, "root_batch_size": root_batch_size,
                       "seed": seed + player}
                try:
                    batch_results = []
                    remaining = roots
                    while remaining:
                        batch = min(remaining, root_batch_size)
                        batch_results.append(traverser.run_traversals(
                            player, batch, profile=True, commit_records=False,
                            suffix_repeats=trainer.traverser_suffix_repeats,
                        ))
                        trainer._action_value_records.clear()
                        remaining -= batch
                    torch.cuda.synchronize()
                    values = torch.cat([result["root_values"] for result in batch_results])
                    row.update(
                        seconds=time.perf_counter() - start,
                        peak_allocated_gib=max(result["peak_allocated_bytes"] for result in batch_results) / 2**30,
                        sampled_claim_edges=sum(result["sampled_claim_edges"] for result in batch_results),
                        regret_records=sum(result["regret_records"] for result in batch_results),
                        root_value_mean=float(values.mean()),
                        root_value_sd=float(values.std(unbiased=True)) if len(values) > 1 else None,
                    )
                    key = (player, roots, root_batch_size)
                    if mode == "sampled":
                        sampled_values[key] = values.clone()
                    elif key in sampled_values:
                        differences = values - sampled_values[key]
                        row["paired_mean_difference_vs_sampled"] = float(differences.mean())
                        row["paired_sd_difference_vs_sampled"] = (
                            float(differences.std(unbiased=True)) if len(differences) > 1 else None
                        )
                    if mode in {"uncached", "first_uncached"}:
                        root_values[(mode, key)] = values.clone()
                    elif mode in {"cached", "first_cached"} and (
                        mode.replace("cached", "uncached"), key
                    ) in root_values:
                        row["max_uncached_root_value_difference"] = float(
                            (values - root_values[(mode.replace("cached", "uncached"), key)]).abs().max()
                        )
                except RuntimeError as error:
                    if "out of memory" not in str(error).lower():
                        raise
                    row["error"] = "CUDA out of memory"
                    torch.cuda.empty_cache()
                row["likelihood"] = dict(traverser.likelihood_stats)
                row["cached_histories"] = len(traverser.shallow_cache)
                results.append(row)
                print(json.dumps(row), flush=True)
            del traverser
            gc.collect()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=2)
    parser.add_argument("--root-batch-size", type=int, default=128)
    parser.add_argument("--row-caps", type=int, nargs="+", default=[4096, 8192])
    parser.add_argument("--cache-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--modes", nargs="+", default=["sampled", "uncached", "cached"],
                        choices=["sampled", "uncached", "cached", "first_uncached", "first_cached"])
    parser.add_argument("--opportunities", type=int, nargs="*", default=[])
    parser.add_argument("--hand-samples", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if any(count < 1 for count in args.opportunities) or any(count < 1 for count in args.hand_samples):
        parser.error("opportunities and hand-samples must be positive")
    torch.set_num_threads(2)
    trainer = load_frozen_trainer(args.checkpoint, args.q_model)
    results = benchmark(trainer, modes=args.modes, roots=args.roots,
                        root_batch_size=args.root_batch_size,
                        row_caps=args.row_caps, cache_size=args.cache_size, seed=args.seed,
                        opportunities=args.opportunities, hand_sample_counts=args.hand_samples)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
