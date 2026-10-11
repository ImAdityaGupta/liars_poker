#!/usr/bin/env python3
"""CPU-only storage and call-query pilots for 18- and 30-claim recipes."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

from liars_poker.core import GameSpec, card_rank, possible_starting_hands
from liars_poker.policies.neural import InfosetEncoder, NeuralMLP


SPECS = {
    "18": GameSpec(ranks=4, suits=4, hand_size=2,
                   claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
                   suit_symmetry=True),
    "30": GameSpec(ranks=5, suits=4, hand_size=3,
                   claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "Quads"),
                   suit_symmetry=True),
}


def seconds(function, repeats: int) -> float:
    function()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    return (time.perf_counter() - start) / repeats


def legal_from_history(history: np.ndarray) -> np.ndarray:
    claims = history.shape[1]
    last = np.where(history > 0, np.arange(claims), -1).max(axis=1)
    legal = np.empty((len(history), claims + 1), dtype=np.bool_)
    legal[:, 0] = last >= 0
    legal[:, 1:] = np.arange(claims)[None, :] > last[:, None]
    return legal


def reservoir_pilot(spec: GameSpec, rows: int, batch: int, repeats: int) -> dict:
    encoder = InfosetEncoder(spec)
    rng = np.random.default_rng(17)
    hands = rng.multinomial(spec.hand_size, [1 / spec.ranks] * spec.ranks,
                            size=rows).astype(np.uint8)
    last = rng.integers(-1, encoder.k, size=rows)
    history = rng.integers(0, 2, size=(rows, encoder.k), dtype=np.uint8)
    history &= (np.arange(encoder.k)[None, :] <= last[:, None])
    visited = np.flatnonzero(last >= 0)
    history[visited, last[visited]] = 1
    legal = legal_from_history(history)
    target = rng.random((rows, encoder.action_dim), dtype=np.float32) * legal
    target /= target.sum(axis=1, keepdims=True)
    weights = rng.integers(1, 20_001, size=rows).astype(np.float32)
    features = np.concatenate((hands, history), axis=1).astype(np.float32)
    baseline = (torch.from_numpy(features), torch.from_numpy(target),
                torch.from_numpy(legal), torch.from_numpy(weights))

    def pack() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (hands.copy(), np.packbits(history, axis=1, bitorder="little"),
                target.astype(np.float16), weights.copy())

    packed = pack()
    pack_s = seconds(pack, repeats)
    indices = rng.integers(0, rows, size=min(batch, rows), dtype=np.int64)
    torch_indices = torch.from_numpy(indices)

    def sample_baseline() -> tuple[torch.Tensor, ...]:
        return tuple(part.index_select(0, torch_indices) for part in baseline)

    def sample_packed() -> tuple[torch.Tensor, ...]:
        sampled_hands = packed[0][indices]
        sampled_history = np.unpackbits(packed[1][indices], axis=1,
                                        count=encoder.k, bitorder="little")
        sampled_features = np.concatenate((sampled_hands, sampled_history), axis=1)
        sampled_legal = legal_from_history(sampled_history)
        return (torch.from_numpy(sampled_features.astype(np.float32)),
                torch.from_numpy(packed[2][indices].astype(np.float32)),
                torch.from_numpy(sampled_legal),
                torch.from_numpy(packed[3][indices]))

    sampled_baseline = sample_baseline()
    sampled_packed = sample_packed()
    assert torch.equal(sampled_baseline[0], sampled_packed[0])
    assert torch.equal(sampled_baseline[2], sampled_packed[2])
    assert torch.equal(sampled_baseline[3], sampled_packed[3])
    target_error = (sampled_baseline[1] - sampled_packed[1]).abs().max().item()
    baseline_s = seconds(sample_baseline, repeats)
    packed_s = seconds(sample_packed, repeats)
    baseline_bytes = sum(part.numpy().nbytes for part in baseline) / rows
    packed_bytes = sum(part.nbytes for part in packed) / rows
    return {
        "rows": rows,
        "sample_batch": len(indices),
        "baseline_bytes_per_record": baseline_bytes,
        "packed_bytes_per_record": packed_bytes,
        "packed_two_player_8m_gib": 16_000_000 * packed_bytes / 1024**3,
        "packed_two_player_40m_gib": 80_000_000 * packed_bytes / 1024**3,
        "encode_all_rows_s": pack_s,
        "baseline_sample_s": baseline_s,
        "packed_decode_sample_s": packed_s,
        "max_target_abs_error": target_error,
        "features_masks_weights_exact": True,
    }


def call_query_pilot(spec: GameSpec, width: int, public_rows: int,
                     repeats: int) -> dict:
    encoder = InfosetEncoder(spec)
    rng = np.random.default_rng(23)
    hand_types = list(possible_starting_hands(spec))
    hand_counts = torch.tensor([
        [sum(card_rank(card, spec) == rank for card in hand)
         for rank in range(1, spec.ranks + 1)] for hand in hand_types
    ], dtype=torch.float32)
    histories = torch.from_numpy(rng.integers(0, 2, size=(public_rows, encoder.k),
                                                 dtype=np.uint8).astype(np.float32))
    features = torch.cat((hand_counts[None, :, :].expand(public_rows, -1, -1),
                          histories[:, None, :].expand(-1, len(hand_types), -1)), dim=2)
    features = features.reshape(-1, encoder.base_input_dim)
    model = NeuralMLP(encoder.input_dim, encoder.action_dim, (width, width)).eval()
    nn.init.normal_(model.net[-1].weight, std=0.01)
    first = model.net[0]
    assert isinstance(first, nn.Linear)

    def standard() -> torch.Tensor:
        with torch.inference_mode():
            return model(features)

    def split_first_layer() -> torch.Tensor:
        with torch.inference_mode():
            hand_term = functional.linear(hand_counts, first.weight[:, :spec.ranks])
            history_term = functional.linear(histories, first.weight[:, spec.ranks:], first.bias)
            hidden = torch.relu(hand_term[None, :, :] + history_term[:, None, :])
            return model.net[2:](hidden.reshape(-1, width))

    maximum_error = (standard() - split_first_layer()).abs().max().item()
    return {
        "width": width,
        "public_rows": public_rows,
        "opponent_hand_types": len(hand_types),
        "queried_rows": len(hand_types) * public_rows,
        "standard_forward_s": seconds(standard, repeats),
        "split_first_layer_s": seconds(split_first_layer, repeats),
        "max_output_abs_error": maximum_error,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", choices=SPECS, required=True)
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--sample-batch", type=int, default=16_384)
    parser.add_argument("--call-public-rows", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    spec = SPECS[args.spec]
    width = 512 if args.spec == "18" else 2048
    report = {
        "spec": args.spec,
        "device": "cpu",
        "threads": args.threads,
        "reservoir": reservoir_pilot(spec, args.rows, args.sample_batch, args.repeats),
        "call_queries": call_query_pilot(spec, width, args.call_public_rows, args.repeats),
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
