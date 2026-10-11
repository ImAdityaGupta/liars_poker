#!/usr/bin/env python3
"""Report non-finite strategy replay and optimizer state in a trainer checkpoint."""

import argparse
from pathlib import Path

import torch


def tensor_report(name: str, value: torch.Tensor) -> None:
    tensor = value.detach().cpu()
    finite = torch.isfinite(tensor) if tensor.is_floating_point() else torch.ones_like(tensor, dtype=torch.bool)
    bad = int((~finite).sum())
    print(f"{name}: shape={tuple(tensor.shape)} dtype={tensor.dtype} nonfinite={bad}", flush=True)
    if tensor.ndim and bad:
        rows = (~finite.reshape(finite.shape[0], -1).all(dim=1)).nonzero().flatten()
        print(f"  bad_rows={rows[:20].tolist()}", flush=True)
        for row in rows[:5].tolist():
            sample = tensor[row]
            bad_columns = (~finite[row]).nonzero().flatten().tolist()
            print(f"  row[{row}]={sample.tolist()} bad_columns={bad_columns}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    for player, buffer in enumerate(state["strategy_buffers"], start=1):
        print(f"strategy_player{player} keys={sorted(buffer)} size={buffer.get('size')}", flush=True)
        for key in ("features", "targets", "legal_masks", "weights"):
            value = buffer.get(key)
            if torch.is_tensor(value):
                tensor_report(f"strategy_player{player}.{key}", value)
        targets = buffer.get("targets")
        masks = buffer.get("legal_masks")
        weights = buffer.get("weights")
        if torch.is_tensor(targets):
            legal_targets = targets * masks if torch.is_tensor(masks) else targets
            sums = legal_targets.sum(dim=1)
            print(f"  target_sum_range=({float(sums.min())}, {float(sums.max())}) "
                  f"target_sum_nonunit={int((~torch.isclose(sums, torch.ones_like(sums), atol=1e-4, rtol=1e-4)).sum())}",
                  flush=True)
            bad_sums = (~torch.isclose(sums, torch.ones_like(sums), atol=1e-4, rtol=1e-4)).nonzero().flatten()
            for row in bad_sums[:5].tolist():
                print(f"  target_row[{row}] sum={float(sums[row])} "
                      f"values={targets[row].tolist()} "
                      f"mask={masks[row].tolist() if torch.is_tensor(masks) else 'none'}", flush=True)
            print(f"  target_minmax=({float(targets.min())}, {float(targets.max())})", flush=True)
        if torch.is_tensor(weights):
            print(f"  weight_range=({float(weights.min())}, {float(weights.max())})", flush=True)
    for player, optimizer in enumerate(state["strategy_optimizers"], start=1):
        bad_tensors = 0
        total_tensors = 0
        for parameter_state in optimizer["state"].values():
            for key, value in parameter_state.items():
                if torch.is_tensor(value) and value.is_floating_point():
                    total_tensors += 1
                    bad_tensors += int(not torch.isfinite(value).all())
        print(f"strategy_optimizer{player}: nonfinite_tensors={bad_tensors}/{total_tensors}", flush=True)


if __name__ == "__main__":
    main()
