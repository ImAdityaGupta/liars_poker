from dataclasses import replace
import json
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch

from liars_poker.core import GameSpec
from liars_poker.eval.neural_snapshot_queue import evaluate_snapshot, read_scores, run_queue, snapshot_jobs
from liars_poker.eval.neural_run_monitor import payload
from liars_poker.serialization import load_policy, save_policy
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.training.cfr_plus_69 import d8m_settings, experiment_settings, scheduled_edge_target, q_fit_cadence
from liars_poker.training.cfr_plus_edge_budget import allocated_roots
from scripts.run_cfr_plus_69_sparse_adaptive import install_q, load_run, main, save_checkpoint


def parsed_args(config_path, run_dir):
    with patch.object(sys, "argv", ["runner", "--run-dir", str(run_dir), "--config", str(config_path)]):
        with patch("scripts.run_cfr_plus_69_sparse_adaptive.run") as run:
            main()
    return run.call_args.args[0]


def configuration(spec):
    return {"recipe": "d8m", "spec": spec.to_dict(), "device": "cpu", "root_weights": [1, 1],
            "regret_hidden_sizes": [8], "strategy_hidden_sizes": [8], "q_hidden_size": 8,
            "regret_train_steps": 1, "strategy_train_steps": 1, "regret_batch_size": 16,
            "regret_buffer_capacity": 16384, "strategy_buffer_capacity": 16384,
            "traversal_batch_size": 16, "edge_target": 400, "edge_max_k": 128,
            "k_start": 64, "k_end": 64, "q_fit_iterations": 5, "q_fit_steps": 1,
            "q_fit_batch_size": 16, "snapshot_iterations": 10, "o4_steps": 2, "o4_batch": 16}


def test_explicit_config_and_historical_root_defaults(tmp_path):
    spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, hand_size_p2=2)
    path = tmp_path / "config.json"
    config = configuration(spec)
    path.write_text(json.dumps(config))
    args = parsed_args(path, tmp_path / "run")
    loaded = experiment_settings(args)
    assert loaded["spec"] == spec.to_dict()
    assert loaded["regret_record_weighting"] == "unit"
    assert loaded["q_fit_iterations"] == 5
    config.pop("root_weights")
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="root_weights"):
        experiment_settings(args)
    config["root_weights"] = [2, 1]
    config["edge_schedule"] = [{"iteration": 100, "edge_target": 800}]
    config.pop("q_fit_iterations")
    path.write_text(json.dumps(config))
    loaded = experiment_settings(args)
    assert loaded["q_fit_iterations"] == 250000
    assert scheduled_edge_target(loaded, 99) == 400
    assert scheduled_edge_target(loaded, 100) == 800
    assert q_fit_cadence(loaded, 800) == 125000
    assert q_fit_cadence({**loaded, "q_fit_iterations": 5, "q_fit_tracks_edge_schedule": False}, 800) == 5
    state = {"regret_records_per_root": [0, 0]}
    assert allocated_roots(loaded, state) == (43, 21)
    historical = {**loaded}
    historical.pop("root_weights")
    assert allocated_roots(historical, {"regret_records_per_root": [0, 0]}) == (13, 52)
    loaded["root_weights"] = [1, 1]
    state["regret_records_per_root"] = [500, 20]
    assert allocated_roots(loaded, state) == (26, 32)
    state["regret_records_per_root"][0] = 20000
    with pytest.raises(RuntimeError, match="one root"):
        allocated_roots(loaded, state)


@pytest.mark.parametrize("sizes,exact", [((1, 2), False), ((2, 1), True)])
def test_actual_cpu_launcher_publication_evaluation_and_resume(tmp_path, sizes, exact):
    spec = GameSpec(2, 3, sizes[0], ("RankHigh", "Pair"), True, exact, sizes[1])
    config = configuration(spec)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    run = tmp_path / "run"
    command = [sys.executable, "scripts/run_cfr_plus_69_sparse_adaptive.py", "--run-dir", str(run),
               "--config", str(path), "--max-iterations", "10"]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    summary = json.loads((run / "summary.json").read_text())
    assert summary["iteration"] == 10
    assert GameSpec.from_dict(summary["spec"]) == spec
    q_fits = [json.loads(line) for line in (run / "q_fit.jsonl").read_text().splitlines()]
    assert [row["iteration"] for row in q_fits] == [5, 10]
    state = torch.load(run / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    assert state["action_value_replay"]["validation_size"] > 0
    assert state["action_value_fitter"]["hidden_size"] == 8
    published = snapshot_jobs(run)
    assert len(published) == 1
    policy, loaded_spec = load_policy(published[0]["policy"])
    assert loaded_spec == spec
    assert policy.encoder.action_dim == len(policy.rules.claims) + 1 + int(exact)
    output = run / "sampled_evaluation"
    run_queue(run, games=12, block_games=6, workers=1)
    result = json.loads((output / published[0]["snapshot"] / "summary.json").read_text())
    assert result["games_per_seat"] == 12
    assert result["spec"] == spec.to_dict()
    assert payload(run)["evaluations"][0]["iteration"] == 10
    assert payload(run)["status"]["spec"] == spec.to_dict()
    assert result["low"] <= result["exploitability_estimate"] <= result["high"]
    before = list((output / published[0]["snapshot"]).glob("scores_*.npz"))
    run_queue(run, games=12, block_games=6)
    assert list((output / published[0]["snapshot"]).glob("scores_*.npz")) == before
    with pytest.raises(ValueError, match="identity"):
        evaluate_snapshot(published[0], output / published[0]["snapshot"], seed=18, depth=1, games=2)
    command[-1] = "11"
    resumed = subprocess.run(command, capture_output=True, text=True, timeout=180)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert json.loads((run / "summary.json").read_text())["iteration"] == 11
    args = parsed_args(path, run)
    ordered = experiment_settings(args)
    ordered["spec"] = replace(spec, hand_size=sizes[1], hand_size_p2=sizes[0]).to_dict()
    with pytest.raises(ValueError, match="Manifest"):
        load_run(run, ordered)
    wrong = NeuralPolicy(GameSpec.from_dict(ordered["spec"]), hidden_sizes=(8,))
    save_policy(wrong, published[0]["policy"])
    with pytest.raises(ValueError, match="ordered spec"):
        snapshot_jobs(run)


def test_reference_preset_is_explicit_about_weights_and_shapes():
    spec = GameSpec(6, 4, 3, ("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
                    True, True, 5)
    config = d8m_settings(spec)
    assert config["regret_record_weighting"] == "unit"
    assert config["action_schedule"] == [1, 8, 8]
    assert config["regret_train_steps"] == 120
    assert config["q_fit_iterations"] == 12


def test_parallel_evaluation_matches_serial_and_keeps_contiguous_shards(tmp_path):
    spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, True, 2)
    policy = NeuralPolicy(spec, hidden_sizes=(8,))
    run = tmp_path / "run"
    snapshot = run / "snapshots" / "00000001i"
    snapshot.mkdir(parents=True)
    save_policy(policy, str(snapshot / "average_policy"))
    (snapshot / "READY.json").write_text(json.dumps({"spec": spec.to_dict(), "iteration": 1,
                                                   "measured_training_min": 0.01}))
    (run / "manifest.json").write_text(json.dumps({"settings": {"spec": spec.to_dict()}}))
    run_queue(run, games=8, block_games=4, workers=2)
    parallel = read_scores(run / "sampled_evaluation" / snapshot.name)
    run_queue(run, output=run / "serial", games=8, block_games=8)
    np.testing.assert_allclose(parallel, read_scores(run / "serial" / snapshot.name), atol=1e-12)
    assert not (run / "sampled_evaluation" / "worker.lock").exists()


def test_live_recursive_q_and_rng_resume_with_exact(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        spec = GameSpec(2, 3, 1, ("RankHigh", "Pair"), True, True, 2)
        path = tmp_path / "config.json"
        path.write_text(json.dumps(configuration(spec)))
        run = tmp_path / "run"
        run.mkdir()
        config = experiment_settings(parsed_args(path, run))
        trainer, progress, replay, fitter, controller = load_run(run, config)
        fitter.ready = True
        install_q(trainer, fitter, run)
        trainer.run_iteration(traversals_per_player=(2, 3))
        progress["iteration"] = trainer.iteration
        save_checkpoint(trainer, run, progress, replay, fitter, controller)
        expected = trainer.run_iteration(traversals_per_player=(2, 3))
        resumed, _, _, resumed_fitter, _ = load_run(run, config)
        assert resumed_fitter.ready
        assert resumed.traverser_action_baseline == "learned"
        assert resumed.spec == spec
        observed = resumed.run_iteration(traversals_per_player=(2, 3))
        np.testing.assert_allclose(observed["regret_loss"], expected["regret_loss"], atol=1e-7)
        np.testing.assert_allclose(observed["strategy_loss"], expected["strategy_loss"], atol=1e-7)
        for expected_model, actual_model in zip(trainer.regret_nets, resumed.regret_nets):
            for expected_parameter, actual_parameter in zip(expected_model.parameters(), actual_model.parameters()):
                torch.testing.assert_close(expected_parameter, actual_parameter, rtol=0, atol=1e-7)
    finally:
        torch.set_num_threads(previous_threads)
