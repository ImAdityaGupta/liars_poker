import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import sys

import torch

from scripts.evaluate_cfr_plus_69_match_queue import (
    append_batch, candidates, result_path, select_jobs,
)
from scripts.monitor_cfr_plus_69_lr_screen import HTML, confidence, payload
from scripts.select_cfr_plus_69_lr_continuations import make_plan
from scripts.queue_cfr_plus_69_lr_continuations import run_continuation
from scripts.run_cfr_plus_69_sparse_adaptive import (
    configure_snapshot_cadence, prepare_fork, schedule_snapshot, settings,
)


def config(rate: float) -> dict:
    args = argparse.Namespace(
        seed=17, smoke=True, traversal_batch_size=8, k_start=8, k_end=8,
        ramp_iterations=100, snapshot_minutes=30, checkpoint_minutes=60,
        q_fit_minutes=5, q_fit_iterations=None, q_fit_steps=1, o4_steps=1, o4_batch=32,
        regret_lr_mode="fixed", regret_fixed_lr=rate,
        snapshot_schedule_minutes=[10, 20, 30, 45, 60],
    )
    return settings(args)


class LRScreenTests(unittest.TestCase):
    def test_fork_can_change_action_schedule_and_reset_batch_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "source", Path(directory) / "wide"
            source.mkdir()
            target.mkdir()
            source_config = config(3e-4)
            source_config["action_schedule"] = [69, 8, 8]
            source_config["q_fit_iterations"] = 12
            target_config = {**source_config, "action_schedule": [69, 16, 16]}
            (source / "manifest.json").write_text(json.dumps({"settings": source_config}))
            state = {
                "config": {"traverser_action_sample_schedule": (69, 8, 8),
                           "regret_train_steps": 24, "strategy_train_steps": 6},
                "experiment_progress": {
                    "iteration": 100, "measured_training_s": 600.0,
                    "cumulative_roots": [100, 400], "pending_snapshot": None,
                    "edge_controller": {"block_edges": 10, "block_iterations": 1},
                    "traversal_batch_controller": {"batches": [512, 512]},
                },
            }
            torch.save(state, source / "latest_checkpoint.pt")
            prepare_fork(source, target, target_config)
            fork = torch.load(target / "latest_checkpoint.pt", weights_only=False)
            self.assertEqual(fork["config"]["traverser_action_sample_schedule"], (69, 16, 16))
            self.assertNotIn("traversal_batch_controller", fork["experiment_progress"])
            self.assertEqual(fork["experiment_progress"]["edge_controller"]["block_edges"], 0)

    def test_resumed_cadence_preserves_recipe_and_uses_fork_relative_quarter_hours(self) -> None:
        progress = {"measured_training_s": 300 + 71 * 60,
                    "fork_start_training_s": 300, "snapshot_index": 5,
                    "next_snapshot_s": 300 + 90 * 60}
        original = config(1e-4)
        configure_snapshot_cadence(progress, 15)
        self.assertEqual(progress["next_snapshot_s"], 300 + 75 * 60)
        self.assertEqual([schedule_snapshot(progress, original) for _ in range(4)],
                         ["0075m", "0090m", "0105m", "0120m"])
        self.assertEqual(original, config(1e-4))

    def test_continuation_uses_its_own_interpreter_when_launcher_has_no_python_on_path(self) -> None:
        with patch("scripts.queue_cfr_plus_69_lr_continuations.subprocess.run") as launch:
            run_continuation(Path("/runs/screen"), "L1", 125)
        command = launch.call_args.args[0]
        self.assertEqual(command[-3:], ["L1", str(Path("/runs/screen/prefix")), "125"])
        self.assertEqual(launch.call_args.kwargs["env"]["PYTHON"], sys.executable)
        self.assertTrue(launch.call_args.kwargs["check"])

    def test_fork_keeps_source_state_and_schedules_relative_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "source", Path(directory) / "L1"
            source.mkdir()
            target.mkdir()
            source_config = config(3e-4)
            source_config.pop("snapshot_schedule_minutes")
            (source / "manifest.json").write_text(
                json.dumps({"settings": source_config}), encoding="utf-8",
            )
            state = {
                "experiment_progress": {
                    "iteration": 713, "measured_training_s": 301.0,
                    "cumulative_roots": [3000, 12000],
                    "cumulative_sampled_claim_edges": 23456,
                    "pending_snapshot": None, "next_q_fit_s": 600.0,
                },
                "action_value_replay": {"sentinel": 42},
                "action_value_fitter": {"sentinel": 43},
                "regret_lr_controller": {"sentinel": 44},
            }
            torch.save(state, source / "latest_checkpoint.pt")
            prepare_fork(source, target, config(1e-4))
            saved = torch.load(target / "latest_checkpoint.pt", weights_only=False)
            progress = saved["experiment_progress"]
            self.assertEqual(saved["action_value_replay"], state["action_value_replay"])
            self.assertEqual(saved["action_value_fitter"], state["action_value_fitter"])
            self.assertEqual(progress["iteration"], 713)
            self.assertEqual(progress["next_q_fit_s"], 600.0)
            self.assertEqual(progress["next_snapshot_s"], 901.0)
            self.assertEqual(progress["fork_start_sampled_claim_edges"], 23456)
            labels = []
            for minute in (10, 20, 30, 45, 60, 90):
                progress["measured_training_s"] = 301.0 + 60 * minute
                labels.append(schedule_snapshot(progress, config(1e-4)))
            self.assertEqual(labels, ["0010m", "0020m", "0030m", "0045m",
                                      "0060m", "0090m"])

    @unittest.skipUnless(shutil.which("zstd"), "zstd is required")
    def test_compressed_fork_preserves_source_and_initial_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source, target = Path(directory) / "source", Path(directory) / "fork"
            source.mkdir()
            target.mkdir()
            source_config = {**config(1e-3), "compressed_checkpoint": True, "checkpoint_format": "zstd"}
            target_config = {**source_config, "regret_fixed_lr": 3e-4}
            (source / "manifest.json").write_text(json.dumps({"settings": source_config}), encoding="utf-8")
            progress = {"iteration": 20000, "measured_training_s": 5400.0,
                        "cumulative_roots": [100, 400], "cumulative_sampled_claim_edges": 4_000_000_000,
                        "pending_snapshot": "00020000i", "checkpoint_id": "source"}
            (source / "controller_state.json").write_text(
                json.dumps({**progress, "pending_snapshot": None}), encoding="utf-8")
            uncompressed = source / "latest_checkpoint.pt"
            torch.save({"experiment_progress": progress, "sentinel": 42}, uncompressed)
            compressed = source / "latest_checkpoint.pt.zst"
            subprocess.run(["zstd", "-q", "-f", str(uncompressed), "-o", str(compressed)], check=True)
            uncompressed.unlink()
            original = compressed.read_bytes()

            prepare_fork(source, target, target_config)

            self.assertEqual(compressed.read_bytes(), original)
            self.assertFalse((target / "latest_checkpoint.pt").exists())
            self.assertTrue((target / "latest_checkpoint.pt.zst").exists())
            restored = target / "restored.pt"
            subprocess.run(["zstd", "-q", "-d", "-f", str(target / "latest_checkpoint.pt.zst"),
                            "-o", str(restored)], check=True)
            saved = torch.load(restored, map_location="cpu", weights_only=False)
            self.assertEqual(saved["sentinel"], 42)
            self.assertEqual(saved["experiment_progress"]["fork_start_iteration"], 20000)
            self.assertEqual(saved["experiment_progress"]["fork_start_training_s"], 5400.0)
            self.assertEqual(json.loads((target / "manifest.json").read_text())["settings"], target_config)

    def test_queue_prioritizes_new_snapshot_then_keeps_extending(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label in ("0010m", "0020m"):
                snapshot = root / "incoming" / "L1" / label
                (snapshot / "average_policy").mkdir(parents=True)
                (snapshot / "average_policy" / "metadata.json").write_text("{}")
                (snapshot / "READY.json").write_text("{}")
            staging = root / "incoming" / "L1" / ".staging_0030m"
            (staging / "average_policy").mkdir(parents=True)
            (staging / "average_policy" / "metadata.json").write_text("{}")
            (staging / "READY.json").write_text("{}")
            self.assertEqual(len(candidates(root)), 2)
            opponents = {"J": "j", "S": "s"}
            jobs = select_jobs(root, opponents, set(), set(), 2)
            self.assertEqual(jobs[0]["snapshot"], "0020m")
            for label in ("0010m", "0020m"):
                for opponent in opponents:
                    append_batch(result_path(root, "L1", label, opponent), [
                        {"replicate": index, "score": 0.5} for index in range(20)
                    ])
            jobs = select_jobs(root, opponents, set(), set(), 2)
            self.assertTrue(jobs)
            self.assertEqual(jobs[0]["snapshot"], "0020m")
            self.assertEqual(jobs[0]["tier"], 2)

    def test_dashboard_reads_replicates_and_reports_uncertainty(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "incoming" / "L3" / "0030m"
            (snapshot / "average_policy").mkdir(parents=True)
            (snapshot / "average_policy" / "metadata.json").write_text("{}")
            (snapshot / "READY.json").write_text(
                json.dumps({"iteration": 1000, "measured_training_min": 35.0}),
            )
            (root / "snapshot_edge_totals.json").write_text(json.dumps({
                "L3": {"0030m": {"iteration": 1000, "cumulative_sampled_claim_edges": 123456}},
                "L1": {"0030m": {"iteration": 999, "cumulative_sampled_claim_edges": 111}},
            }))
            for opponent in ("J", "S"):
                append_batch(result_path(root, "L3", "0030m", opponent), [
                    {"replicate": 0, "score": 0.48},
                    {"replicate": 1, "score": 0.52},
                ])
            challenger = root / "incoming" / "L1" / "0030m"
            (challenger / "average_policy").mkdir(parents=True)
            (challenger / "average_policy" / "metadata.json").write_text("{}")
            (challenger / "READY.json").write_text("{}")
            for opponent in ("J", "S"):
                append_batch(result_path(root, "L1", "0030m", opponent), [
                    {"replicate": 0, "score": 0.52},
                    {"replicate": 1, "score": 0.56},
                ])
            rows = {row["arm"]: row for row in payload(root)["matches"]}
            row = rows["L3"]
            self.assertEqual(row["cumulative_sampled_claim_edges"], 123456)
            self.assertIsNone(rows["L1"]["cumulative_sampled_claim_edges"])
            self.assertEqual(row["panel"]["reps"], 2)
            self.assertAlmostEqual(row["panel"]["mean"], 0.5)
            self.assertLess(row["panel"]["low"], 0.5)
            self.assertGreater(row["panel"]["high"], 0.5)
            self.assertAlmostEqual(rows["L1"]["delta_vs_L3"]["mean"], 0.04)
            self.assertIsNone(confidence([]))
            self.assertIn("capped bars show 95% confidence intervals", HTML)
            self.assertIn("ctx.moveTo(x-5,low)", HTML)

    def test_continuation_plan_waits_for_complete_60m_panel_then_selects_top_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "training").mkdir()
            (root / "training" / "L10.json").write_text(
                json.dumps({"status": "target_reached"}), encoding="utf-8",
            )
            for arm, score in (("L1", 0.53), ("L3", 0.51), ("L10", 0.49)):
                snapshot = root / "incoming" / arm / "0060m"
                (snapshot / "average_policy").mkdir(parents=True)
                (snapshot / "READY.json").write_text("{}", encoding="utf-8")
                for opponent in ("J", "S"):
                    append_batch(root / "results" / arm / "0060m" / f"{opponent}.jsonl", [
                        {"replicate": index, "score": score} for index in range(20)
                    ])
            plan = make_plan(root, ["L1", "L3", "L10"], 20)
            self.assertEqual(plan["selected_arms"], ["L1", "L3"])
            self.assertEqual(plan["scores"]["L1"]["replicates"], 20)
            (root / "training" / "L10.json").write_text(
                json.dumps({"status": "running"}), encoding="utf-8",
            )
            self.assertIsNone(make_plan(root, ["L1", "L3", "L10"], 20))


if __name__ == "__main__":
    unittest.main()
