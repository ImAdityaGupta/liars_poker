"""The historical combined recipe, with the Exact rule as the only game change."""

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from liars_poker import EXACT, GameSpec, InfoSet
from liars_poker.algo.br_exact_dense_to_dense import best_response_dense
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.serialization import load_policy
from liars_poker.training.average_policy_refit import fit_one, freeze_input
from scripts import run_cfr_plus_18_neural_recipe_ablations as runner
from scripts.evaluate_cfr_plus_18_fit_snapshot import compile_current


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("allow_exact", [False, True])
def test_combined_recipe_parameters_and_cpu_iteration(allow_exact):
    trainer = runner.make_trainer("O_inverse_P", device="cpu", allow_exact=allow_exact,
                                 regret_capacity=4096, strategy_capacity=4096,
                                 traversal_batch_size=2048)
    assert trainer.spec == replace(runner.SPEC, allow_exact=allow_exact)
    assert len(trainer.rules.claims) == 18
    assert trainer.encoder.action_dim == 19 + allow_exact
    assert trainer.encoder.input_dim == 22
    assert trainer.regret_hidden_sizes == (512, 512)
    assert trainer.strategy_hidden_sizes == (256, 256)
    assert trainer.regret_train_steps == 24
    assert trainer.strategy_train_steps == 6
    assert trainer.batch_size == 1024
    assert trainer.regret_target_mode == "aggregate_then_clip"
    assert trainer.regret_accumulation_mode == "cumulative"
    assert trainer.regret_increment_reach_mode == "none"
    assert trainer.regret_positive_weight == 0
    assert trainer.call_averaging
    assert trainer.call_averaging_opportunities is None
    assert not trainer.encoder.claim_probability_features
    assert trainer.traverser_action_sample_count is None
    assert trainer.traverser_action_sample_fraction is None
    assert trainer.traverser_action_sample_schedule is None
    assert trainer.strategy_weighting == "linear"
    assert all(buffer.device.type == "cpu" for buffer in trainer.strategy_buffers)
    assert runner.roots(0, "O_inverse_P") == (320, 1536)
    assert runner.roots(20_000, "O_inverse_P") == (9856, 49152)
    assert runner.scheduled_regret_lr(1000, "inverse") == 1e-3
    assert runner.scheduled_regret_lr(5000, "inverse") == pytest.approx(2e-4)
    assert runner.scheduled_regret_lr(20000, "inverse") == 1e-4
    trainer.regret_train_steps = trainer.strategy_train_steps = 1
    trainer.batch_size = trainer.regret_batch_size = 16
    row = trainer.run_iteration(traversals_per_player=(4, 8))
    assert all(size > 0 for size in row["regret_buffer_sizes"])
    assert all(size > 0 for size in row["strategy_buffer_sizes"])
    assert np.isfinite(row["regret_loss"]).all()
    assert np.isfinite(row["strategy_loss"]).all()


def test_exact_frozen_o4_and_all_policy_kinds_evaluate_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "SPEC", GameSpec(2, 2, 1, ("RankHigh", "Pair"), True))
    trainer = runner.make_trainer("O_inverse_P", device="cpu", allow_exact=True,
                                 regret_capacity=256, strategy_capacity=256)
    trainer.regret_train_steps = trainer.strategy_train_steps = 1
    trainer.batch_size = trainer.regret_batch_size = 16
    trainer.run_iteration(traversals_per_player=(4, 8))
    progress = {"iteration": trainer.iteration, "training_s": 1., "pending": False}
    directory = runner.policy_snapshot(trainer, tmp_path, progress)
    frozen = directory / "FIT_INPUT.pt"
    freeze_input(trainer, frozen, {"measured_training_s": 1.})
    nets_before = [copy.deepcopy(network.state_dict()) for network in trainer.strategy_nets]
    optimizers_before = copy.deepcopy([optimizer.state_dict() for optimizer in trainer.strategy_optimizers])
    fit_one(frozen, steps=2, batch_size=16, threads=1)
    for before, network in zip(nets_before, trainer.strategy_nets):
        for name, parameter in network.state_dict().items():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
    for before, optimizer in zip(optimizers_before, trainer.strategy_optimizers):
        after = optimizer.state_dict()
        assert before["param_groups"] == after["param_groups"]
        for parameter_id, values in before["state"].items():
            for name, value in values.items():
                torch.testing.assert_close(value, after["state"][parameter_id][name], rtol=0, atol=0)
    for kind in ("current", "online", "average"):
        policy, spec = load_policy(str(directory / f"{kind}_policy"))
        assert spec == trainer.spec
        root = policy.action_probs(InfoSet(0, (1,), ()))
        after_claim = policy.action_probs(InfoSet(1, (1,), (0,)))
        assert root.get(EXACT, 0) == 0
        assert EXACT in after_claim
        assert sum(after_claim.values()) == pytest.approx(1.)
        dense = compile_current(policy) if kind == "current" else compile_neural_to_dense(policy)
        _, result = best_response_dense(spec, dense, store_state_values=False)
        scores = result["computer"].exploitability()
        assert all(0 <= score <= 1 for score in scores)
        assert sum(scores) >= 1 - 1e-7
    checkpoint = tmp_path / "checkpoint.pt"
    trainer.save_checkpoint(checkpoint)
    restored = DeepCFRPlusTrainer.load_checkpoint(checkpoint)
    assert restored.spec == trainer.spec
    assert restored.call_averaging
    assert restored.regret_accumulation_mode == "cumulative"
    assert restored.regret_target_mode == "aggregate_then_clip"
    restored.run_iteration(traversals_per_player=(4, 8))
    assert restored.iteration == 2


def test_actual_18e_cli_smoke_snapshot_refit_resume_and_game_guard(tmp_path):
    environment = os.environ.copy()
    environment.update(RECIPE_DEVICE="cpu", RECIPE_FIT_DEVICE="cpu", RECIPE_FIT_STEPS="2",
                       RECIPE_FIT_BATCH="16", RECIPE_REGRET_CAPACITY="4096",
                       RECIPE_STRATEGY_CAPACITY="4096", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, str(ROOT / "scripts/run_cfr_plus_18_neural_recipe_ablations.py"),
               "train", "--output-root", str(tmp_path), "--arm", "O_inverse_P",
               "--regret-schedule", "inverse", "--traversal-batch-size", "2048",
               "--iterations", "2", "--snapshot-every", "2", "--smoke-test", "--allow-exact"]
    for _ in range(2):
        result = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                text=True, timeout=180)
        assert result.returncode == 0, result.stdout + result.stderr
    run = tmp_path / "O_inverse_P"
    assert json.loads((run / "summary.json").read_text())["iteration"] == 2
    assert len((run / "training.jsonl").read_text().splitlines()) == 2
    directory = run / "policy_snapshots/00002"
    for kind in ("current", "online", "average"):
        policy, spec = load_policy(str(directory / f"{kind}_policy"))
        assert spec == replace(runner.SPEC, allow_exact=True)
        assert policy.encoder.action_dim == 20
    result = subprocess.run(command[:-1], cwd=ROOT, env=environment, capture_output=True,
                            text=True, timeout=180)
    assert result.returncode != 0
    assert "Manifest mismatch" in result.stderr


def test_monitor_does_not_apply_ordinary_game_value_to_exact(tmp_path, monkeypatch):
    from scripts import monitor_cfr_plus_18_neural_recipe_ablations as monitor

    run = tmp_path / "O_inverse_P"
    run.mkdir()
    (run / "evaluations_o4.jsonl").write_text(json.dumps(
        {"iteration": 500, "exploitability": .1, "p_first": .7, "p_second": .4}) + "\n")
    monkeypatch.setattr(monitor, "ARMS", ("O_inverse_P",))
    monkeypatch.setattr(monitor, "COLORS", {"O_inverse_P": "#be123c"})
    monkeypatch.setattr(monitor, "FIRST_PLAYER_VALUE", None)
    captured = []
    close = monitor.plt.close
    monkeypatch.setattr(monitor.plt, "close", captured.append)
    assert monitor.figure(tmp_path, "scores").startswith(b"\x89PNG")
    figure = captured[-1]
    np.testing.assert_allclose(figure.axes[1].lines[0].get_ydata(), [.7])
    np.testing.assert_allclose(figure.axes[2].lines[0].get_ydata(), [.4])
    assert figure.axes[0].get_yscale() == "log"
    assert figure.axes[1].get_yscale() == "linear"
    close(figure)


def test_supervisor_refuses_cross_game_control_before_launch(tmp_path, monkeypatch):
    from scripts import supervise_cfr_plus_18_combined_recipe as supervisor

    monkeypatch.setattr(sys, "argv", ["supervisor", "--output-root", str(tmp_path / "run"),
                                    "--shared-lock-root", str(tmp_path), "--allow-exact",
                                    "--control-dir", str(tmp_path / "old_control")])
    with pytest.raises(SystemExit) as error:
        supervisor.main()
    assert error.value.code == 2
    assert not (tmp_path / "run").exists()


def test_supervisor_lock_rejects_duplicates_and_releases(tmp_path):
    from scripts.supervise_cfr_plus_18_neural_recipe_ablations import exclusive_run

    with exclusive_run(tmp_path):
        with pytest.raises(RuntimeError, match="Another supervisor"):
            with exclusive_run(tmp_path):
                pytest.fail("Duplicate supervisor acquired the lock")
    with exclusive_run(tmp_path):
        assert (tmp_path / ".supervisor.lock").is_file()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_actual_18e_cuda_aggregation_and_terminal_averaging():
    trainer = runner.make_trainer("O_inverse_P", device="cuda", allow_exact=True,
                                 regret_capacity=4096, strategy_capacity=4096,
                                 traversal_batch_size=4)
    trainer.regret_train_steps = trainer.strategy_train_steps = 1
    trainer.batch_size = trainer.regret_batch_size = 16
    row = trainer.run_iteration(traversals_per_player=(4, 8))
    assert np.isfinite(row["regret_loss"]).all()
    assert np.isfinite(row["strategy_loss"]).all()
    assert all(count > 0 for count in row["visited_infosets"])
