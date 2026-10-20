import json
from pathlib import Path
import tempfile
import unittest
import shutil
import subprocess

import numpy as np

from scripts.evaluate_cfr_plus_69_depth1_call_queue import (
    choose_continuation_job, choose_job, game_inputs, import_j_pilot, queue_preview,
    read_games,
)
from scripts.monitor_cfr_plus_69_lr_screen import HTML, payload


class DepthOneQueueTests(unittest.TestCase):
    def test_dashboard_has_log_log_iteration_plot(self):
        self.assertIn('id="chartBRIter"', HTML)
        self.assertIn("graph('chartBRIter',brData,'BR',true,'iteration',true)", HTML)
        self.assertIn("Math.log10(value)", HTML)

    def test_dashboard_has_log_log_edge_plot(self):
        self.assertIn('id="chartBREdges"', HTML)
        self.assertIn("graph('chartBREdges',brData,'BR',true,'edges',true)", HTML)
        self.assertIn("Own-claim edges (billions, log scale)", HTML)

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_dashboard_javascript_syntax(self):
        javascript = HTML.split("<script>", 1)[1].split("</script>", 1)[0]
        subprocess.run([shutil.which("node"), "--check"], input=javascript,
                       text=True, encoding="utf-8", check=True, capture_output=True, timeout=20)

    @unittest.skipUnless(shutil.which("node"), "Node is not installed")
    def test_dashboard_ticks_are_readable_and_in_range(self):
        javascript = HTML.split("function axisTicks", 1)[1].split("function graph", 1)[0]
        checks = """
const assert = require('node:assert/strict');
assert.deepEqual(axisTicks(0,120,false),[0,25,50,75,100]);
assert.deepEqual(axisTicks(100,10000,true),[100,500,2000,10000]);
const narrow=axisTicks(.21,.35,true);
assert.ok(narrow.length>0);
assert.ok(narrow.every(value=>value>=.21&&value<=.35));
assert.equal(tickLabel(.30000000001),'0.3');
"""
        subprocess.run([shutil.which("node")], input="function axisTicks" + javascript + checks,
                       text=True, encoding="utf-8", check=True, capture_output=True, timeout=20)

    def test_newest_missing_snapshot_precedes_refinement(self):
        items = [{"arm": "L1", "snapshot": "0060m", "completed": 1000},
                 {"arm": "L3", "snapshot": "0120m", "completed": 0},
                 {"arm": "J", "snapshot": "0240m", "completed": 2000}]
        selected, target = choose_job(items)
        self.assertEqual((selected["arm"], target), ("L3", 2000))
        items[0]["completed"] = 2000
        items[1]["completed"] = 2000
        self.assertEqual(choose_job(items)[1], 10000)

    def test_inputs_are_independent_of_resume_batch_size(self):
        probabilities = np.array([0.2, 0.8])
        whole = [game_inputs(17, game, probabilities, 6) for game in range(8)]
        resumed = [game_inputs(17, game, probabilities, 6) for game in range(4, 8)]
        for earlier, later in zip(whole[4:], resumed):
            np.testing.assert_array_equal(earlier[0], later[0])
            np.testing.assert_array_equal(earlier[1], later[1])

    def test_continuation_blocks_keep_cache_warm_but_yield_to_new_snapshot(self):
        items = [{"arm": "A", "snapshot": "00010000i", "completed": 12000},
                 {"arm": "B", "snapshot": "00011000i", "completed": 12000}]
        selected, target, key, limit = choose_continuation_job(
            items, 2000, 10000, True, 5000, None, 0)
        self.assertEqual((selected["arm"], target), ("B", 17000))
        items[1]["completed"] = 13000
        selected, target, key, limit = choose_continuation_job(
            items, 2000, 10000, True, 5000, key, limit)
        self.assertEqual((selected["arm"], target), ("B", 17000))
        items.append({"arm": "C", "snapshot": "00012000i", "completed": 0})
        selected, target, key, limit = choose_continuation_job(
            items, 2000, 10000, True, 5000, key, limit)
        self.assertEqual((selected["arm"], target, key), ("C", 2000, None))

    def test_continuous_queue_favors_recent_snapshots_without_starving_old_ones(self):
        items = [{"arm": "D", "snapshot": "00033000i", "completed": 20000},
                 {"arm": "D", "snapshot": "00033500i", "completed": 32000},
                 {"arm": "D", "snapshot": "00034000i", "completed": 30000}]
        selected, _ = choose_job(items, continuous=True)
        self.assertEqual(selected["snapshot"], "00034000i")
        preview = queue_preview(items, continuous=True)["items"]
        self.assertEqual(preview[0]["snapshot"], "00034000i")
        self.assertEqual(preview[0]["recency_weight"], 4)
        items[2]["completed"] = 50000
        selected, _ = choose_job(items, continuous=True)
        self.assertEqual(selected["snapshot"], "00033000i")

    def test_reuses_only_call_scores_and_does_not_import_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "screen"
            target = root / "opponents/J"
            target.mkdir(parents=True)
            (target / "metadata.json").write_text("{}")
            pilot = base / "cfr69_depth1_value_pilot"
            pilot.mkdir()
            (pilot / "manifest.json").write_text(json.dumps({"target": str(target)}))
            (pilot / "summary.json").write_text(json.dumps({"timing_s": {"call": 1.0}}))
            records = [{"game": game, "arm": arm, "first": 0.6, "second": 0.7}
                       for game in range(2) for arm in ("fitted", "call", "value")]
            (pilot / "games.jsonl").write_text("\n".join(json.dumps(row) for row in records))
            import_j_pilot(root)
            path = root / "depth1_call/J/0240m/games.jsonl"
            self.assertEqual(len(read_games(path)), 2)
            original = path.read_text()
            import_j_pilot(root)
            self.assertEqual(path.read_text(), original)
            summary = json.loads(path.with_name("summary.json").read_text())
            self.assertAlmostEqual(summary["exploitability_estimate"], 0.3)
            result = payload(root)
            self.assertEqual(result["depth1_call"]["results"][0]["games_per_seat"], 2)


if __name__ == "__main__":
    unittest.main()
