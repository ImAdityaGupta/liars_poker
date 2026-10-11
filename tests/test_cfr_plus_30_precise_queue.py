import sys
import unittest
from argparse import Namespace


@unittest.skipIf(sys.platform == "win32", "Evaluator queue uses POSIX file locking")
class PreciseEvaluationQueueTests(unittest.TestCase):
    def test_priority_arms_precede_other_snapshots(self) -> None:
        from scripts.evaluate_cfr_plus_30_precise import ordered_targets

        found = [
            {"id": "old_600", "arm": "old", "snapshot": "0600m"},
            {"id": "risk_030", "arm": "cfr30_risk_guided_20261011", "snapshot": "0030m"},
            {"id": "q512_090", "arm": "recursive512", "snapshot": "0090m"},
            {"id": "risk_060", "arm": "cfr30_risk_guided_20261011", "snapshot": "0060m"},
            {"id": "q512_120", "arm": "recursive512", "snapshot": "0120m"},
        ]
        ordered = ordered_targets(found, ["cfr30_risk_guided_*", "recursive512"])
        self.assertEqual([item["id"] for item in ordered], [
            "risk_060", "q512_120", "old_600", "q512_090", "risk_030",
        ])

    def test_background_topups_accept_both_arms(self) -> None:
        from scripts.evaluate_cfr_plus_30_precise import extra_target

        args = Namespace(extra_shards=-1,
                         extra_arm=["cfr30_risk_guided_*", "recursive512"],
                         extra_control_id="")
        self.assertTrue(extra_target({"arm": "cfr30_risk_guided_20261011", "id": "risk"}, args))
        self.assertTrue(extra_target({"arm": "recursive512", "id": "q512"}, args))
        self.assertFalse(extra_target({"arm": "old", "id": "old"}, args))


if __name__ == "__main__":
    unittest.main()
