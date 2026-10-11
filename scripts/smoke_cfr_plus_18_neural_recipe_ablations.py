#!/usr/bin/env python3
"""Quick CPU checks for the four GPU recipe arms; writes only to a temp dir."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.policies.neural import InfosetEncoder, compile_neural_to_dense
from liars_poker.serialization import load_policy, save_policy
from scripts.run_cfr_plus_18_neural_recipe_ablations import ARMS, make_trainer, roots, scheduled_regret_lr


def check_call_values(trainer: DeepCFRPlusTrainer) -> None:
    traverser = GPUDeepCFRPlusTraverser(trainer)
    truth = traverser.truth_by_hand.float()
    prior = traverser.opponent_prior
    own = 0
    claim = 0
    posterior = prior[own]
    direct = ((1 - 2 * truth[claim, own]) * posterior).sum()
    derived = traverser._averaged_call_values(
        0, 0, torch.tensor([claim]), torch.tensor([0]),
        traverser.opponent_hand_counts[own:own + 1], posterior[None, :],
    )[0]
    torch.testing.assert_close(derived, direct)
    encoder = InfosetEncoder(trainer.spec, claim_probability_features=True)
    for hand in range(len(prior)):
        key = int((traverser.opponent_hand_counts[hand].long() * traverser.hand_powers).sum())
        expected = (truth[:, hand, :] * prior[hand]).sum(dim=1)
        torch.testing.assert_close(torch.tensor(encoder.claim_probability_table[key]), expected)
    p1, p2, total = traverser._sample_deals(100)
    last = torch.randint(0, traverser.k, (100,))
    deals = torch.arange(100)
    for player in (0, 1):
        own_counts = p1 if player == 0 else p2
        other_counts = p2 if player == 0 else p1
        other_ids = traverser._hand_ids(other_counts)
        forced = torch.nn.functional.one_hot(other_ids, len(prior)).float()
        for caller in (0, 1):
            sampled = traverser._terminal_values(last, deals, caller=caller,
                traverser=player, total_counts=total)
            averaged = traverser._averaged_call_values(player, caller,
                last, deals, own_counts, forced)
            torch.testing.assert_close(averaged, sampled)
    # Conditioning on an opponent call uses the same policy probabilities as
    # sampling the real opponent action, including for hypothetical hands.
    history = traverser.history.append(traverser.history.zeros(1), torch.tensor([0]))
    last = torch.tensor([0])
    likelihood = traverser._opponent_action_likelihoods(
        1, history, last, torch.tensor([0]))[0]
    history_bits = traverser.history.features(history).expand(len(prior), -1)
    x = trainer.encoder.extend_torch(torch.cat(
        (traverser.opponent_hand_counts, history_bits), dim=1))
    mask = traverser.legal_masks[1:2].expand(len(prior), -1)
    _, strategy = traverser._regrets_and_strategy(1, x, mask)
    torch.testing.assert_close(likelihood, strategy[:, 0])
    call_mass = prior[own] * likelihood
    call_probability = call_mass.sum()
    observed = call_mass / call_probability
    correct_call = ((2 * truth[0, own] - 1) * observed).sum()
    averaged_call = traverser._averaged_call_values(0, 1, last,
        torch.tensor([0]), traverser.opponent_hand_counts[own:own + 1],
        observed[None, :])[0]
    torch.testing.assert_close(averaged_call, correct_call)
    torch.testing.assert_close(call_probability * averaged_call,
        (call_mass * (2 * truth[0, own] - 1)).sum())


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ARMS:
            trainer = make_trainer(arm, device="cpu", regret_capacity=10_000,
                                   strategy_capacity=10_000)
            # Tiny fitting dimensions for the smoke run; the production runner
            # uses the full settings, validated separately on the VM.
            trainer.regret_train_steps = 1
            trainer.strategy_train_steps = 1
            trainer.batch_size = 32
            trainer.regret_batch_size = 32
            trainer.traversal_batch_size = 4
            trainer.run_iteration(traversals_per_player=(4, 8) if arm in ("P", "O_inverse_P") else 4)
            if arm in ("O", "O_inverse_P"):
                check_call_values(trainer)
            if arm == "O_inverse_P":
                assert roots(20_000, arm) == (9_856, 49_152)
                assert scheduled_regret_lr(1_000, "inverse") == 1e-3
                assert scheduled_regret_lr(20_000, "inverse") == 1e-4
            policy = trainer.average_policy()
            path = Path(tmp) / arm
            save_policy(policy, str(path))
            loaded, spec = load_policy(str(path))
            assert spec == trainer.spec
            assert loaded.encoder.input_dim == trainer.encoder.input_dim
            if arm == "F":
                compile_neural_to_dense(loaded, batch_size=8192)
            checkpoint = Path(tmp) / f"{arm}.pt"
            torch.save(trainer.checkpoint_dict(), checkpoint)
            resumed = DeepCFRPlusTrainer.load_checkpoint(checkpoint, device="cpu")
            assert resumed.iteration == 1
            assert resumed.strategy_buffers[0].device.type == "cpu"
            resumed.run_iteration(traversals_per_player=2)
            print(f"{arm}: two iterations, checkpoint/resume, policy roundtrip OK", flush=True)


if __name__ == "__main__":
    main()
