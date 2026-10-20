from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json


def receive(root, archive):
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".screen_upload_", dir=root) as directory:
        staging = Path(directory)
        with tarfile.open(archive) as bundle:
            for member in bundle.getmembers():
                destination = (staging / member.name).resolve()
                if not destination.is_relative_to(staging.resolve()) or not member.isfile():
                    raise ValueError("Unsafe policy upload member")
            bundle.extractall(staging, filter="data")
        for ready in staging.glob("*/*/READY.json"):
            target = root / "incoming" / ready.parent.parent.name / ready.parent.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not (target / "READY.json").exists():
                os.replace(ready.parent, target)
    archive.unlink()


def evaluation_results(root):
    return {"status": json.loads((root / "depth1_call/status.json").read_text())
            if (root / "depth1_call/status.json").exists() else {},
            "results": [json.loads(path.read_text())
                        for path in (root / "depth1_call").glob("*/*/summary.json")]}


def run(args):
    args.root.mkdir(parents=True, exist_ok=True)
    ledger = args.root / "published.json"
    published = set(json.loads(ledger.read_text())) if ledger.exists() else set()
    ssh = ["ssh", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           "-p", str(args.eval_port), f"root@{args.eval_host}"]
    transport = (f"ssh -i {args.ssh_key} -o BatchMode=yes -o ConnectTimeout=10 "
                 f"-o ServerAliveInterval=30 -o ServerAliveCountMax=3 -p {args.eval_port}")
    while True:
        try:
            if not published:
                subprocess.run(ssh + [f"mkdir -p {args.eval_root}"], check=True, timeout=30)
            ready_paths = sorted(path for path in args.root.glob("*/snapshots/*/READY.json")
                                 if f"{path.parents[2].name}/{path.parent.name}" not in published)
            if ready_paths:
                ready = ready_paths[0]
                arm = ready.parents[2].name
                snapshot = ready.parent.name
                archive_name = f"policy_upload_{arm}_{snapshot}.tar.gz"
                archive = args.root / archive_name
                if not archive.exists():
                    with tarfile.open(archive, "w:gz", compresslevel=1) as bundle:
                        prefix = f"{arm}/{snapshot}"
                        bundle.add(ready, arcname=prefix + "/READY.json")
                        for path in (ready.parent / "average_policy").rglob("*"):
                            if path.is_file():
                                bundle.add(path, arcname=prefix + "/average_policy/" + str(path.relative_to(ready.parent / "average_policy")))
                remote_archive = args.eval_root + f"/policy_upload_{args.root.name}_{arm}_{snapshot}.tar.gz"
                atomic_json(args.root / "publisher_status.json", {"status": "uploading", "arm": arm,
                                                                   "snapshot": snapshot, "bytes": archive.stat().st_size,
                                                                   "updated_unix": time.time()})
                subprocess.run(["rsync", "-a", "--partial", "--append-verify", "--timeout=120",
                                "-e", transport, str(archive),
                                f"root@{args.eval_host}:{remote_archive}"], check=True, timeout=3600)
                subprocess.run(ssh + [f"cd /root/liars_poker && /venv/main/bin/python scripts/publish_cfr69_allocation_screen.py --receive --root {args.eval_root} --archive {remote_archive}"], check=True, timeout=120)
                published.add(f"{arm}/{snapshot}")
                atomic_json(ledger, sorted(published))
                archive.unlink()
            result = subprocess.run(ssh + [f"cd /root/liars_poker && /venv/main/bin/python scripts/publish_cfr69_allocation_screen.py --export --root {args.eval_root}"],
                                    capture_output=True, text=True, check=True, timeout=45)
            atomic_json(args.root / "depth1_results.json", json.loads(result.stdout))
            atomic_json(args.root / "publisher_status.json", {"status": "running", "published": len(published), "updated_unix": time.time()})
            if args.monitor_host:
                atomic_json(args.root / "checkpoint_sizes.json", {
                    path.parent.name: path.stat().st_size / 1024**3
                    for path in args.root.glob("*/latest_checkpoint.pt.gz")})
                transport = f"ssh -i {args.ssh_key} -o BatchMode=yes -o ConnectTimeout=10 -p {args.monitor_port}"
                subprocess.run(["rsync", "-az", "--timeout=60", "-e", transport,
                                "--include=*/", "--include=training.jsonl", "--include=summary.json",
                                "--include=screen_status.json", "--include=publisher_status.json",
                                "--include=manifest.json", "--include=depth1_results.json",
                                "--include=checkpoint_sizes.json", "--exclude=*",
                                str(args.root) + "/", f"root@{args.monitor_host}:{args.monitor_root}/"],
                               check=True, timeout=120)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            atomic_json(args.root / "publisher_status.json", {"status": "retrying", "error": str(error), "updated_unix": time.time()})
            print(f"[publisher] retrying: {error}", flush=True)
        if args.once:
            return
        time.sleep(20)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--eval-host")
    parser.add_argument("--eval-port", type=int)
    parser.add_argument("--eval-root")
    parser.add_argument("--ssh-key", type=Path)
    parser.add_argument("--receive", action="store_true")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--monitor-host")
    parser.add_argument("--monitor-port", type=int, default=22)
    parser.add_argument("--monitor-root")
    args = parser.parse_args()
    if args.receive:
        receive(args.root, args.archive)
    elif args.export:
        print(json.dumps(evaluation_results(args.root)))
    else:
        if not all((args.eval_host, args.eval_port, args.eval_root, args.ssh_key)):
            parser.error("Publishing requires the evaluator endpoint, root and SSH key")
        if args.monitor_host and not args.monitor_root:
            parser.error("Monitor mirroring requires a destination root")
        run(args)


if __name__ == "__main__":
    main()
