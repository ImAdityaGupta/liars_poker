from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.queue_cfr_plus_69_edge_allocation import ARMS
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json, utc


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def main():
    parser = argparse.ArgumentParser(description="Publish edge-allocation progress and completed O4 policies")
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--eval-host", required=True)
    parser.add_argument("--eval-port", type=int, required=True)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--eval-root", required=True)
    args = parser.parse_args()
    ledger_path = args.run_root / "published.json"
    published = read_json(ledger_path)
    while True:
        try:
            bundle = {"rotation": read_json(args.run_root / "edge_allocation_status.json"),
                      "training": {arm: read_json(args.run_root / arm / "summary.json") for arm in ARMS},
                      "updated_utc": utc()}
            bundle["rotation"]["edge_target"] = read_json(args.run_root / "edge_target.json").get("edge_target", 10_000_000)
            local = args.run_root / "edge_status_bundle.json"
            atomic_json(local, bundle)
            temporary = args.eval_root + "/edge_status_bundle.json.tmp"
            subprocess.run(["scp", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                            "-P", str(args.eval_port), str(local), f"root@{args.eval_host}:{temporary}"],
                           check=True, timeout=45)
            subprocess.run(["ssh", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
                            "-p", str(args.eval_port), f"root@{args.eval_host}",
                            f"mv '{temporary}' '{args.eval_root}/edge_status_bundle.json'"], check=True, timeout=30)
            for arm in ARMS:
                labels = sorted(path.parent.name for path in (args.run_root / arm / "snapshots").glob("*/READY.json"))
                if set(labels) - set(published.get(arm, [])):
                    subprocess.run(["bash", str(ROOT / "scripts/publish_cfr_plus_69_eval.sh"),
                                    str(args.run_root / arm), arm, args.eval_host, str(args.eval_port),
                                    str(args.ssh_key), args.eval_root, "--once"], check=True, timeout=300)
                    published[arm] = labels
                    atomic_json(ledger_path, published)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"[publisher] retrying after: {error}", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
