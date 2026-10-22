"""Compare a saved first-response overlay with B using exact B/J root reach."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.env import Rules
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


def load_br(path: Path) -> tuple[BatchedLimitedBestResponse, object]:
    policy, spec = load_policy(str(path))
    policy.device = torch.device("cpu")
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    return BatchedLimitedBestResponse(policy, depth=1), spec


def top_actions(probs: np.ndarray, actions: list[int], rules: Rules) -> list[dict]:
    indices = np.argsort(-probs)[:4]
    return [{"action": rules.render_action(actions[i]),
             "probability": float(probs[i])} for i in indices if probs[i] > 0.01]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--j", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--root-mass-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    base, spec = load_br(args.base)
    other, other_spec = load_br(args.j)
    if other_spec != spec:
        raise ValueError("B/J game specs differ")
    rules = Rules(spec)
    opening = np.load(args.opening).astype(np.float64)
    panel = json.loads(args.panel.read_text())["panels"]["100"]["roots"]
    deal = np.asarray([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in base.hands]
        for h0 in base.hands
    ], dtype=np.float64)
    deal /= deal.sum()
    hand_prior = deal.sum(axis=1)
    original_opening = base._probs(0)[:, 1:].astype(np.float64)
    opening_tv = float(np.sum(hand_prior *
                       .5 * np.abs(opening-original_opening).sum(axis=1)))
    opening_blocks = {}
    for kind in dict.fromkeys(kind for kind, _ in rules.claims):
        ids = [i for i, (k, _) in enumerate(rules.claims) if k == kind]
        opening_blocks[kind] = {
            "B": float(np.sum(hand_prior * original_opening[:, ids].sum(axis=1))),
            "P22": float(np.sum(hand_prior * opening[:, ids].sum(axis=1))),
        }
    report: dict = {"opening_tv_P22_vs_B": opening_tv,
                    "opening_mass_by_kind": opening_blocks, "opponents": {}}
    for opponent_name, opponent in (("B", base), ("J", other)):
        ref = json.loads((args.root_mass_dir /
                          f"p22_{opponent_name}_first_response_root_mass.json").read_text())
        ref_mass = {(x["c"], x["r"]): x["game_mass"] for x in ref["all_roots"]}
        p2_rows = {c: opponent._probs(1 << c).astype(np.float64)
                   for c in {int(x["c"]) for x in panel}}
        family_mass = {"B": defaultdict(float), "P1": defaultdict(float)}
        exact_action_mass = {"B": defaultdict(float), "P1": defaultdict(float)}
        call_by_truth_bin = defaultdict(lambda: {"mass": 0.0, "B_call": 0.0,
                                                 "P1_call": 0.0})
        call_by_raise_kind = defaultdict(lambda: {"mass": 0.0, "B_call": 0.0,
                                                  "P1_call": 0.0, "tv": 0.0})
        roots = []
        infosets = []
        panel_mass = 0.0
        total_tv = 0.0
        absolute_call_B = 0.0
        absolute_call_P1 = 0.0
        expected_raise_distance_B = 0.0
        expected_raise_distance_P1 = 0.0
        raise_mass_B = 0.0
        raise_mass_P1 = 0.0
        max_mass_error = 0.0
        for item in panel:
            c, r = int(item["c"]), int(item["r"])
            hand_pair = deal * opening[:, c, None] * p2_rows[c][None, :, r+1]
            hand_mass = hand_pair.sum(axis=1)
            root_mass = float(hand_mass.sum())
            max_mass_error = max(max_mass_error,
                                 abs(root_mass-ref_mass.get((c,r),0.0)))
            panel_mass += root_mass
            actions = [CALL, *range(r+1, base.k)]
            cols = [0, *[a+1 for a in actions[1:]]]
            B = base._probs((1 << c) | (1 << r))[:, cols].astype(np.float64)
            P = np.load(args.policies / f"c{c:02d}_r{r:02d}" / "policy_P01.npy")
            tv = .5 * np.abs(P-B).sum(axis=1)
            root_tv = float(np.dot(hand_mass, tv))
            total_tv += root_tv
            b_call = float(np.dot(hand_mass, B[:, 0]))
            p_call = float(np.dot(hand_mass, P[:, 0]))
            absolute_call_B += b_call
            absolute_call_P1 += p_call
            raise_kind = rules.claims[r][0]
            group = call_by_raise_kind[raise_kind]
            group["mass"] += root_mass
            group["B_call"] += b_call
            group["P1_call"] += p_call
            group["tv"] += root_tv
            for index, action in enumerate(actions):
                family = "CALL" if action == CALL else rules.claims[action][0]
                family_mass["B"][family] += float(np.dot(hand_mass, B[:, index]))
                family_mass["P1"][family] += float(np.dot(hand_mass, P[:, index]))
                label = rules.render_action(action)
                exact_action_mass["B"][label] += float(np.dot(hand_mass, B[:, index]))
                exact_action_mass["P1"][label] += float(np.dot(hand_mass, P[:, index]))
                if action != CALL:
                    b_action_mass = float(np.dot(hand_mass, B[:, index]))
                    p_action_mass = float(np.dot(hand_mass, P[:, index]))
                    raise_mass_B += b_action_mass
                    raise_mass_P1 += p_action_mass
                    expected_raise_distance_B += (action-r)*b_action_mass
                    expected_raise_distance_P1 += (action-r)*p_action_mass
            truth = np.asarray(base.truth[r], dtype=np.float64)
            true_given_hand = (hand_pair*truth).sum(axis=1)/np.maximum(hand_mass,1e-30)
            for h in range(len(base.hands)):
                if hand_mass[h] <= 0:
                    continue
                bin_index = min(4, int(5 * true_given_hand[h]))
                bin_name = f"{bin_index/5:.1f}-{(bin_index+1)/5:.1f}"
                bucket = call_by_truth_bin[bin_name]
                bucket["mass"] += float(hand_mass[h])
                bucket["B_call"] += float(hand_mass[h]*B[h,0])
                bucket["P1_call"] += float(hand_mass[h]*P[h,0])
            roots.append({"c":c,"r":r,"opening":rules.render_action(c),
                          "p2_raise":rules.render_action(r),"game_mass":root_mass,
                          "B_call":b_call/root_mass,"P1_call":p_call/root_mass,
                          "weighted_tv":root_tv,"conditional_tv":root_tv/root_mass})
            for h in range(len(base.hands)):
                if hand_mass[h] < 1e-10:
                    continue
                infosets.append({"c":c,"r":r,"opening":rules.render_action(c),
                                 "p2_raise":rules.render_action(r),
                                 "hand":list(base.hands[h]),
                                 "game_mass":float(hand_mass[h]),
                                 "tv":float(tv[h]),
                                 "weighted_tv":float(hand_mass[h]*tv[h]),
                                 "p2_claim_true_given_hand":float(true_given_hand[h]),
                                 "B_call":float(B[h,0]),"P1_call":float(P[h,0]),
                                 "B_top":top_actions(B[h],actions,rules),
                                 "P1_top":top_actions(P[h],actions,rules)})
        if max_mass_error > 1e-6:
            raise ValueError(f"{opponent_name} root masses mismatch: {max_mass_error}")
        report["opponents"][opponent_name] = {
            "panel_game_mass": panel_mass,
            "panel_fraction_of_all_p2_raises": panel_mass/ref["p2_raise_mass"],
            "weighted_tv_per_all_games": total_tv,
            "mean_tv_conditional_on_panel": total_tv/panel_mass,
            "B_call_mass_per_all_games":absolute_call_B,
            "P1_call_mass_per_all_games":absolute_call_P1,
            "B_call_conditional_on_panel":absolute_call_B/panel_mass,
            "P1_call_conditional_on_panel":absolute_call_P1/panel_mass,
            "B_mean_raise_distance":expected_raise_distance_B/raise_mass_B,
            "P1_mean_raise_distance":expected_raise_distance_P1/raise_mass_P1,
            "family_mass_per_all_games":{k:dict(v) for k,v in family_mass.items()},
            "call_by_p2_claim_truth_bin":dict(call_by_truth_bin),
            "top_exact_action_mass_gains":sorted(
                ({"action":key,"B_mass":exact_action_mass["B"].get(key,0.0),
                  "P1_mass":exact_action_mass["P1"].get(key,0.0),
                  "delta":exact_action_mass["P1"].get(key,0.0)-exact_action_mass["B"].get(key,0.0)}
                 for key in set(exact_action_mass["B"])|set(exact_action_mass["P1"])),
                key=lambda x:x["delta"],reverse=True)[:15],
            "top_exact_action_mass_losses":sorted(
                ({"action":key,"B_mass":exact_action_mass["B"].get(key,0.0),
                  "P1_mass":exact_action_mass["P1"].get(key,0.0),
                  "delta":exact_action_mass["P1"].get(key,0.0)-exact_action_mass["B"].get(key,0.0)}
                 for key in set(exact_action_mass["B"])|set(exact_action_mass["P1"])),
                key=lambda x:x["delta"])[:15],
            "by_p2_raise_kind":dict(call_by_raise_kind),
            "top_roots_by_weighted_tv":sorted(roots,key=lambda x:x["weighted_tv"],reverse=True)[:20],
            "top_infosets_by_weighted_tv":sorted(infosets,key=lambda x:x["weighted_tv"],reverse=True)[:20],
            "top_roots_by_call_mass_change":sorted(roots,key=lambda x:abs(x["P1_call"]-x["B_call"])*x["game_mass"],reverse=True)[:20],
            "max_root_mass_report_error":max_mass_error,
        }
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"output":str(args.output),
                      "opening_tv":opening_tv,
                      "opponents":{k:{"panel_mass":v["panel_game_mass"],
                                       "conditional_tv":v["mean_tv_conditional_on_panel"],
                                       "B_call":v["B_call_conditional_on_panel"],
                                       "P1_call":v["P1_call_conditional_on_panel"]}
                                   for k,v in report["opponents"].items()}},indent=2))


if __name__ == "__main__":
    main()
