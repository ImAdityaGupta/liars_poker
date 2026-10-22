"""The LP panel should refill CPU slots when a short root finishes."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_cfr69_guarded_first_response as runner


class LPRootSchedulerTests(unittest.TestCase):
    def test_finished_root_refills_slot_while_slow_root_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            panel = [(0, 1), (0, 2), (0, 3)]
            events = []

            class Child:
                def __init__(self, command, **_kwargs):
                    self.index = int(command[4])
                    self.polls = 0
                    self.returncode = None
                    events.append(("start", self.index))

                def poll(self):
                    if self.returncode is not None:
                        return self.returncode
                    self.polls += 1
                    if self.polls >= (3 if self.index == 0 else 1):
                        c, r = panel[self.index]
                        target = run / "roots" / f"c{c:02d}_r{r:02d}" / "policy_P01.npy"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.touch()
                        self.returncode = 0
                        events.append(("finish", self.index))
                    return self.returncode

                def terminate(self):
                    self.returncode = -1

                def wait(self):
                    return self.returncode

            with patch.object(runner, "RUN", run), \
                    patch.object(runner, "LP_WORKERS", 2), \
                    patch.object(runner.subprocess, "Popen", Child), \
                    patch.object(runner, "status"), \
                    patch.object(runner, "emit"), \
                    patch.object(runner.time, "sleep"):
                runner.solve_lp_panel(panel, ["B"], 1, 0, None)

            self.assertLess(events.index(("start", 2)),
                            events.index(("finish", 0)))
            self.assertEqual(sum(event == "start" for event, _ in events), 3)

    def test_failed_root_retries_with_interior_point(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            methods = []

            class Child:
                def __init__(self, command, **kwargs):
                    self.method = kwargs["env"].get("CFR69_LP_METHOD", "highs-ds")
                    methods.append(self.method)
                    self.returncode = None

                def poll(self):
                    if self.returncode is None:
                        if self.method == "highs-ipm":
                            target = run / "roots" / "c00_r01" / "policy_P01.npy"
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.touch()
                            self.returncode = 0
                        else:
                            self.returncode = 1
                    return self.returncode

                def terminate(self):
                    self.returncode = -1

                def wait(self):
                    return self.returncode

            with patch.object(runner, "RUN", run), \
                    patch.object(runner, "LP_WORKERS", 1), \
                    patch.object(runner.subprocess, "Popen", Child), \
                    patch.object(runner, "status"), \
                    patch.object(runner, "emit"), \
                    patch.object(runner.time, "sleep"):
                runner.solve_lp_panel([(0, 1)], ["B"], 1, 0, None)

            self.assertEqual(methods, ["highs-ds", "highs-ipm"])


if __name__ == "__main__":
    unittest.main()
