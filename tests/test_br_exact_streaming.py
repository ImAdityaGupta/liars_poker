import numpy as np
import pytest
import torch
import json
from argparse import Namespace

from liars_poker.algo.br_exact_dense_to_dense import BestResponseComputerDense, best_response_dense
from liars_poker.algo.br_exact_streaming import StreamingExactBestResponse
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy, compile_neural_to_dense
from liars_poker.policies.tabular_dense import DenseTabularPolicy
from liars_poker.serialization import save_policy
from scripts.run_cfr_plus_30_exact_streaming import finalize, load_solver, prepare, worker


@pytest.mark.parametrize("neural", [False, True])
def test_streaming_full_tree_matches_dense_exact(neural):
    spec = GameSpec(ranks=3, suits=2, hand_size=1,
                    claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
    if neural:
        torch.manual_seed(13)
        policy = NeuralPolicy(spec, hidden_sizes=(16, 16))
        with torch.no_grad():
            for model in (policy.model_p1, policy.model_p2):
                torch.nn.init.normal_(model.net[-1].weight, std=.1)
                torch.nn.init.normal_(model.net[-1].bias, std=.1)
        dense = compile_neural_to_dense(policy)
    else:
        policy = DenseTabularPolicy(spec)
        rng = np.random.default_rng(13)
        policy.S[:] = rng.uniform(.01, 1, policy.S.shape) * policy.legal_mask[:, None, :]
        policy.S[:] /= policy.S.sum(axis=2, keepdims=True)
        policy.recompute_likelihoods()
        dense = policy

    _, reference = best_response_dense(spec, dense, store_state_values=False)
    expected = reference["computer"].exploitability()
    solver = StreamingExactBestResponse(policy, batch_histories=4)
    observed = tuple(solver.seat_value(solver.solve_subtree(
        0, np.ones(solver.hand_count), seat, max_suffix_claims=spec.ranks * 2
    )) for seat in (0, 1))
    np.testing.assert_allclose(observed, expected, atol=1e-6)

    reference_computer = BestResponseComputerDense(spec, dense, store_state_values=False)
    reach = np.asarray([0.6, 0.4, 0.2])
    for seat in (0, 1):
        reference_wins, reference_mass = reference_computer._solve_node(
            1, reach, to_play=1, my_id=seat
        )
        subtree = solver.solve_subtree(1, reach, seat, max_suffix_claims=spec.ranks * 2)
        np.testing.assert_allclose(subtree.weighted_wins, reference_wins, atol=1e-6)
        np.testing.assert_allclose(subtree.mass, reference_mass, atol=1e-6)

    if neural:
        hids = np.asarray([0, 1, 3, 9, 17, 33])
        for seat in (0, 1):
            seat_hids = hids[[int(hid).bit_count() % 2 == seat for hid in hids]]
            np.testing.assert_allclose(
                solver.probabilities(seat_hids, seat), dense.S[seat_hids], atol=1e-6
            )


@pytest.mark.parametrize("allow_exact", [False, True])
def test_checkpointed_frontier_matches_dense_exact(tmp_path, allow_exact):
    spec = GameSpec(ranks=3, suits=2, hand_size=1,
                    claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
    from dataclasses import replace
    spec = replace(spec, allow_exact=allow_exact)
    torch.manual_seed(4)
    policy = NeuralPolicy(spec, hidden_sizes=(12, 12))
    with torch.no_grad():
        for model in (policy.model_p1, policy.model_p2):
            torch.nn.init.normal_(model.net[-1].weight, std=.1)
            torch.nn.init.normal_(model.net[-1].bias, std=.1)
    _, reference = best_response_dense(spec, compile_neural_to_dense(policy), store_state_values=False)
    expected = reference["computer"].exploitability()
    policy_dir = tmp_path / "policy"
    save_policy(policy, str(policy_dir))
    args = Namespace(policy_dir=policy_dir, output_dir=tmp_path / "run",
                     max_suffix_claims=2, batch_histories=4, device="cpu",
                     seat=0, worker_index=0, workers=2)
    solver = load_solver(args.policy_dir, args.device, args.batch_histories)
    prepare(args, solver)
    manifest = json.loads((args.output_dir / "manifest.json").read_text())
    for seat in (0, 1):
        args.seat = seat
        for worker_index in (0, 1):
            args.worker_index = worker_index
            worker(args, solver, manifest)
    finalize(args, solver, manifest)
    summary = json.loads((args.output_dir / "summary.json").read_text())
    np.testing.assert_allclose((summary["p_first"], summary["p_second"]), expected, atol=1e-6)
