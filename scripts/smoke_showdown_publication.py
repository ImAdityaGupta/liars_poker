"""Full-width bounded train/O4/evaluate/resume test, in a diagnostic directory."""
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
output = ROOT / "artifacts/showdown_checks/publication_smoke"
output.mkdir(parents=True, exist_ok=True)
config = json.loads((ROOT / "configs/neural_cfr_plus/showdown_rank6_2v2.json").read_text())
config.update(snapshot_iterations=25, first_snapshot_iteration=20, o4_steps=250, q_fit_iterations=10)
path = output / "config.json"
path.write_text(json.dumps(config, indent=2))
subprocess.run([sys.executable, "-u", "scripts/run_showdown_publication_loop.py", "--run-dir", str(output),
                "--config", str(path), "--boundaries", "20", "25", "--games", "2048", "--final-games", "8192",
                "--trajectory-batch-size", "8192"], cwd=ROOT, check=True)
