import json
import gzip
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from scripts.calibrate_cfr69_allocation import ARMS
from scripts.monitor_cfr69_allocation_calibration import (
    HTML, DashboardResponses, add_total_cumulative_edges, payload, training_payload,
)


class CalibrationTests(unittest.TestCase):
    def test_nine_schedules_include_full_first_entry(self):
        self.assertEqual(len(ARMS), 9)
        self.assertTrue(all(schedule[0] == 69 for schedule in ARMS.values()))
        self.assertEqual(ARMS["C30"], (69, 30, 15, 2))

    def test_projections_use_largest_successful_root_sample(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "calibration.json"
            rows = [{"arm": "A2", "status": "complete", "roots_total": count,
                     "edges_per_root": breadth, "edges": count * breadth, "cost_ratio": 2}
                    for count, breadth in ((5, 200), (80, 100), (80, 120))]
            path.write_text(json.dumps({"status": "complete", "arms": {"A2": [69, 2]}, "rows": rows}))
            data = payload(path)
            self.assertEqual(data["summary"][0]["breadth"], 110)
            self.assertAlmostEqual(data["charts"]["roots"][0]["opponents"]["value"]["mean"], 100000 / 110)

    def test_training_not_launched(self):
        with tempfile.TemporaryDirectory() as directory:
            data = training_payload(Path(directory))
            self.assertEqual(data["status"], "Not launched")
            self.assertEqual(data["rows"], [])

    def test_training_panels_use_actual_iteration_counts_and_times(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for arm in ARMS:
                for suffix in ("L1", "L3"):
                    path = root / f"{arm}_{suffix}" / "training.jsonl"
                    path.parent.mkdir()
                    record = {"iteration": 7, "roots_by_player": [20, 80],
                              "action_sampling": {"sampled_claim_edges": 50000},
                              "timing": {"traversal_s": 2, "regret_training_s": .3,
                                         "strategy_training_s": .2, "q_training_s": 20}}
                    path.write_text(json.dumps(record) + '\n{"iteration":', encoding="utf-8")
            data = training_payload(root)
            self.assertEqual(data["arms_with_logs"], 18)
            self.assertEqual(len(data["rows"]), 18)
            row = data["rows"][0]
            self.assertEqual(row["roots_total"], 100)
            self.assertEqual(row["roots_player1"], 20)
            self.assertEqual(row["roots_player2"], 80)
            self.assertEqual(row["edges_per_root"], 500)
            self.assertEqual(row["cost_ratio"], 4)
            self.assertEqual(data["warnings"], [])

    def test_active_run_shows_next_o4_snapshot_and_q_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arm = "S8X2_K24_EARLY"
            recipe = {"schedule": [69, 8, 8], "snapshot_iterations": 128}
            (root / "screen_status.json").write_text(json.dumps({"status": "running", "active_arm": arm,
                                                                   "arms": {arm: recipe}}))
            run_dir = root / arm
            run_dir.mkdir()
            (run_dir / "summary.json").write_text(json.dumps({"status": "running", "iteration": 41470,
                                                                 "next_q_fit_iteration": 41472}))
            summary = training_payload(root)["summaries"][0]
            self.assertTrue(summary["active"])
            self.assertEqual(summary["next_o4_snapshot_iteration"], 41472)
            self.assertEqual(summary["next_q_fit_iteration"], 41472)
            self.assertIn("next O4 / snapshot i", HTML)
            (run_dir / "summary.json").write_text(json.dumps({"status": "fitting_o4", "iteration": 41472}))
            summary = training_payload(root)["summaries"][0]
            self.assertEqual(summary["next_o4_snapshot_iteration"], 41472)
            (root / "screen_status.json").write_text(json.dumps({"status": "paused", "arms": {arm: recipe}}))
            self.assertIsNone(training_payload(root)["summaries"][0]["next_o4_snapshot_iteration"])

    def test_six_live_panels_present(self):
        for name in ("total", "player1", "player2", "edges", "breadth", "cost"):
            self.assertIn(f'id="train-{name}"', HTML)

    def test_cached_responses_compress_and_filter_without_mutating_full_data(self):
        calls = []
        data = {"training": {"rows": [
            {"arm": "B8_L3", "iteration": 1},
            {"arm": "N8Ref_L3", "iteration": 1},
            {"arm": "NLR6_L6", "iteration": 1}], "summaries": []}}
        def provider():
            calls.append(True)
            return data
        cache = DashboardResponses(provider)
        body, compressed, etag = cache.get("new", "L3")
        self.assertEqual(gzip.decompress(compressed), body)
        self.assertEqual([row["arm"] for row in json.loads(body)["training"]["rows"]], ["N8Ref_L3"])
        self.assertEqual(cache.get("new", "L3")[2], etag)
        self.assertEqual(len(json.loads(cache.get()[0])["training"]["rows"]), 3)
        self.assertEqual(len(calls), 1)
        cache.loaded_at -= 11
        cache.get()
        self.assertEqual(len(calls), 2)

    def test_refresh_keeps_front_canvas_and_does_not_overlap_or_fetch_on_resize(self):
        self.assertIn("document.createElement('canvas')", HTML)
        self.assertIn("output.drawImage(c,0,0)", HTML)
        self.assertIn("if(busy)", HTML)
        self.assertNotIn("setInterval(refresh", HTML)
        self.assertIn("response.status===304", HTML)
        self.assertIn("calibrationPlots(current,true)", HTML)

    def test_every_plot_has_explicit_axis_units_and_scale(self):
        for chart_id in ("train-total", "train-cost", "train-batch", "train-gpu",
                         "eval-iteration", "eval-time", "breadth", "cost", "roots", "edges"):
            self.assertIn(f"'{chart_id}':", HTML)
        self.assertIn("function addAxisLabels()", HTML)
        self.assertIn("className='axis-y'", HTML)
        self.assertIn("GPU utilization / VRAM used (%)", HTML)
        self.assertIn("Traversal microbatch (root lanes)", HTML)

    def test_plateau_plots_hide_finished_arms_and_use_tight_domains(self):
        self.assertIn("hiddenPlateauArms=new Set(['C','F','L','LF','M','D8M_F480'])", HTML)
        self.assertIn("const plateauView=screen==='plateau'", HTML)
        self.assertIn("xDomain:plateauView?plotDomain(field,pad):undefined", HTML)
        self.assertIn("Math.min(...positiveBand)*.97", HTML)
        self.assertIn("Math.max(...positiveBand)*1.03", HTML)
        self.assertIn("data.yDomain?.[0]??minimum(positives)*.7", HTML)
        self.assertIn("data.yDomain?.[1]??maximum(positives)*1.2", HTML)
        self.assertIn("hideReferences:plateauView", HTML)
        self.assertIn("'eval-time','training_minutes',false,'training_min',5", HTML)
        self.assertIn("#eval-iteration,#eval-time,#eval-edges{height:390px}", HTML)

    def test_fork_edges_include_source_total_from_iteration_zero(self):
        rows = [{"arm": "D", "iteration": 30000, "edges": 0},
                {"arm": "D", "iteration": 30002, "edges": 150},
                {"arm": "D", "iteration": 30001, "edges": 100},
                {"arm": "D24", "iteration": 33001, "edges": 250},
                {"arm": "C", "iteration": 33001, "edges": 500}]
        origins = {"D": {"iteration": 30000, "total_edges": 6_000_000_000},
                   "D24": {"iteration": 33000, "total_edges": 9_000_000_000}}
        add_total_cumulative_edges(rows, origins)
        counts = {(row["arm"], row["iteration"]): row["total_cumulative_edges"] for row in rows}
        self.assertIsNone(counts["D", 30000])
        self.assertEqual(counts["D", 30001], 6_000_000_100)
        self.assertEqual(counts["D", 30002], 6_000_000_250)
        self.assertEqual(counts["D24", 33001], 9_000_000_250)
        self.assertIsNone(counts["C", 33001])
        self.assertIn('id="eval-edges"', HTML)
        self.assertIn("renderEvalChart('eval-edges'", HTML)
        self.assertIn("Total own-claim edges from iteration 0 (billions, log scale)", HTML)
        self.assertIn("results.filter(row=>row.iteration>=30000)", HTML)

    def test_fork_edges_use_logged_total_without_source_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arm = "S8X2_K24_EARLY"
            (root / "screen_status.json").write_text(json.dumps({"arms": {arm: {"schedule": [69, 8, 8]}}}))
            path = root / arm / "training.jsonl"
            path.parent.mkdir()
            path.write_text(json.dumps({"iteration": 40577, "roots_by_player": [20, 80],
                                        "action_sampling": {"sampled_claim_edges": 20_000_000},
                                        "cumulative_sampled_claim_edges": 40_629_136_622}) + "\n")
            data = training_payload(root)
            self.assertEqual(data["fork_edge_origins"], {})
            self.assertEqual(data["rows"][0]["total_cumulative_edges"], 40_629_136_622)
            add_total_cumulative_edges(data["rows"], {})
            self.assertEqual(data["rows"][0]["total_cumulative_edges"], 40_629_136_622)

    def test_compact_transport_preserves_every_point_and_original_payload(self):
        rows = [{"arm": "B8_L3", "iteration": iteration, "roots_player1": 10,
                 "roots_player2": 40, "roots_total": 50, "edges": 123456 + iteration,
                 "edges_per_root": (123456 + iteration) / 50, "cost_ratio": 1.23456789}
                for iteration in range(1, 101)]
        cache = DashboardResponses(lambda: {"training": {"rows": rows}})
        body, _, _ = cache.get(compact=True)
        series = json.loads(body)["training"]["series"]["B8_L3"]
        self.assertEqual(len(series), 100)
        self.assertEqual(series[-1], [100, 10, 40, 123556, 1.23456789, None, None, None, None, False, None])
        self.assertEqual(json.loads(cache.get()[0])["training"]["rows"], rows)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_javascript_syntax(self):
        script = HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        subprocess.run([shutil.which("node"), "--check"], input=script, encoding="utf-8",
                       text=True, check=True, capture_output=True, timeout=20)

    @unittest.skipUnless(shutil.which("node"), "Node unavailable")
    def test_log_ticks_show_fine_labels_for_tightly_cropped_y_axis(self):
        javascript = HTML.split("function axisTicks", 1)[1].split("function graph", 1)[0]
        checks = """
const assert = require('node:assert/strict');
assert.deepEqual(axisTicks(.101,.137,true),[.11,.12,.13]);
"""
        subprocess.run([shutil.which("node")], input="function axisTicks" + javascript + checks,
                       encoding="utf-8", text=True, check=True, capture_output=True, timeout=20)


if __name__ == "__main__":
    unittest.main()
