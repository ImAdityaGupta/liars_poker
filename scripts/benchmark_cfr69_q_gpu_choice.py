"""Compare real depth-one choice scores on CPU and in a grouped GPU kernel.

This isolates scoring with policy probabilities already fetched. It does not
claim to benchmark a complete GPU responder or a full continuation root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy, GPUFeatureFirstReplyBR
from liars_poker.infoset import CALL


def grouped_gpu_choices(br: GPUFeatureFirstReplyBR, histories: list[int],
                        hands: np.ndarray, truth: torch.Tensor,
                        not_true: torch.Tensor,
                        dtype: torch.dtype) -> np.ndarray:
    device = br.opponent.device
    count = len(histories)
    n, k = br.n, br.k
    max_actions = max(len([a for a in br._actions(hid) if a != CALL])
                      for hid in histories)
    hcount = len(hands)
    bw = np.empty((count, hcount, n), dtype=np.float64)
    reply = np.zeros((count, max_actions, n, k + 1), dtype=np.float64)
    claims = np.zeros((count, max_actions), dtype=np.int64)
    lengths = np.zeros(count, dtype=np.int64)
    last = np.zeros(count, dtype=np.int64)
    for i, hid in enumerate(histories):
        bw[i] = br.blockers[hands] * br._reach(hid, 0)[None, :]
        actions = [a for a in br._actions(hid) if a != CALL]
        lengths[i] = len(actions)
        last[i] = br._last_claim(hid)
        claims[i, :len(actions)] = actions
        for j, action in enumerate(actions):
            reply[i, j] = br._probs(hid | (1 << action))
    bw_t = torch.as_tensor(bw, device=device, dtype=dtype)
    reply_t = torch.as_tensor(reply, device=device, dtype=dtype)
    hands_t = torch.as_tensor(hands.astype(np.int64), device=device)
    claims_t = torch.as_tensor(claims, device=device)
    last_t = torch.as_tensor(last, device=device)
    opp = torch.arange(n, device=device)
    with torch.inference_mode():
        call_now_truth = not_true[hands_t[None, :, None],
                                  opp[None, None, :], last_t[:, None, None]]
        call_now = (bw_t * call_now_truth).sum(dim=2)
        left = (bw_t[:, :, :, None] * not_true[hands_t][None]).reshape(
            count, hcount, n * k)
        right = reply_t[:, :, :, 1:].reshape(count, max_actions, n * k)
        leaf = torch.bmm(left, right.transpose(1, 2))
        next_truth = truth[hands_t[None, :, None, None],
                           opp[None, None, None, :],
                           claims_t[:, None, :, None]]
        opponent_calls = (bw_t[:, :, None, :] * reply_t[:, None, :, :, 0]
                          * next_truth).sum(dim=3)
        values = torch.cat((call_now[:, :, None], opponent_calls + leaf), dim=2)
        invalid = torch.arange(max_actions, device=device)[None, :] >= torch.as_tensor(
            lengths, device=device)[:, None]
        values[:, :, 1:].masked_fill_(invalid[:, None, :], -torch.inf)
        selected = values.argmax(dim=2)
        actual = torch.where(selected == 0, CALL,
                             claims_t.gather(1, (selected - 1).clamp_min(0)))
    return actual.cpu().numpy().astype(np.int16)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--dtype", choices=("float64", "float32"), default="float64")
    args = ap.parse_args()
    torch.set_num_threads(1)
    opponent = FirstReplyBPolicy(args.blueprint, args.snapshot)
    br = GPUFeatureFirstReplyBR(opponent, depth=1, cache_size=8000,
                                max_batch_histories=512)
    root = (1 << 0) | (1 << 4) | (1 << 5)
    next_claims = (7, 10, 15, 20, 25, 30, 40, 50)
    histories = [root | (1 << claim) for claim in next_claims]
    needed = [hid | (1 << action) for hid in histories
              for action in br._actions(hid) if action != CALL]
    br._fetch(needed)
    for hid in histories:
        br._reach(hid, 0)
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    truth = torch.as_tensor(br._true, device=opponent.device, dtype=dtype)
    not_true = torch.as_tensor(br._not_true, device=opponent.device, dtype=dtype)
    for hand_count in (1, 4, 24, 126):
        hands = np.arange(hand_count, dtype=np.int64)
        for repeat in range(args.repeats):
            then = time.perf_counter()
            expected = np.stack([br._depth_one_choices_for_hands(hid, hands, 0)
                                 for hid in histories])
            cpu_s = time.perf_counter() - then
            torch.cuda.synchronize()
            then = time.perf_counter()
            actual = grouped_gpu_choices(br, histories, hands, truth, not_true,
                                         dtype)
            torch.cuda.synchronize()
            gpu_s = time.perf_counter() - then
            changed = np.argwhere(actual != expected)
            print(json.dumps({"hands_per_history": hand_count,
                              "histories": len(histories), "repeat": repeat,
                              "dtype": args.dtype,
                              "cpu_seconds": cpu_s, "gpu_seconds": gpu_s,
                              "changed_choices": len(changed),
                              "changed_detail": [
                                  {"history_claims": [claim for claim in range(br.k)
                                                      if (histories[i] >> claim) & 1],
                                   "hand": int(hands[j]),
                                   "cpu_action": int(expected[i, j]),
                                   "gpu_action": int(actual[i, j])}
                                  for i, j in changed[:4]]}),
                  flush=True)


if __name__ == "__main__":
    main()
