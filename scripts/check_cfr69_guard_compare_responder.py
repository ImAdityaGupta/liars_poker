"""Check batched versus scalar depth-one choices against the unguarded policy."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solve", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, _ = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    rows = {}
    for c, r in panel:
        policy = np.load(args.solve / "roots" / f"c{c:02d}_r{r:02d}" /
                         "policy_unguarded.npy")
        hid, full = runner.make_response_rows((c, r), runner.action_list(r, opening.shape[1]), policy)
        rows[hid] = full
    br = runner.OverlayResponder(base, opening, rows)
    checks = []
    for history in ((1 << 10), (1 << 10) | (1 << 11) | (1 << 12)):
        hands = np.arange(br.n)
        batched = br.depth_one_choices_many([history] * br.n, hands, 1)
        scalar = np.asarray([br._choice(history, int(h), 1) for h in hands])
        checks.append({"history": history, "hands": br.n,
                       "mismatched_actions": int(np.count_nonzero(batched != scalar))})
    runner.atomic_json(args.out, {"checks": checks})
    print(json.dumps(checks), flush=True)
    if any(x["mismatched_actions"] for x in checks):
        raise AssertionError("Batched and scalar depth-one actions disagree")


if __name__ == "__main__":
    main()
