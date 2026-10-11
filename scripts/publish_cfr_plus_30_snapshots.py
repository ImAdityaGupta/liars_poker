"""Send completed 30-claim policy snapshots to the CPU evaluation VM."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sync_status(run_dir, ssh, destination):
    gpu = {}
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
         "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
        check=True,
    )
    name, utilization, used, total = [part.strip() for part in result.stdout.splitlines()[0].split(",", 3)]
    gpu = {"name": name, "utilization": int(utilization),
           "used_gib": int(used) / 1024, "total_gib": int(total) / 1024}
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            label, amount, *_ = line.split()
            memory[label[:-1]] = int(amount) / 1024**2
    disk = shutil.disk_usage(run_dir)
    training_tail = {}
    training_log = run_dir / "training.jsonl"
    if training_log.is_file():
        with training_log.open("rb") as source:
            source.seek(0, os.SEEK_END)
            size = source.tell()
            source.seek(max(0, size - 8192))
            lines = source.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(lines):
            try:
                training_tail = json.loads(line)
                break
            except ValueError:
                continue
    rolling_checkpoint = run_dir / "latest_checkpoint.pt"
    archives = list((run_dir / "checkpoints").glob("*m.pt"))
    status = {"updated_utc": datetime.now(timezone.utc).isoformat(),
              "host": os.uname().nodename, "run": run_dir.name, "gpu": gpu,
              "load_average": os.getloadavg(), "logical_cpus": os.cpu_count(),
              "mem_available_gib": memory.get("MemAvailable"),
              "mem_total_gib": memory.get("MemTotal"),
              "disk_free_gib": disk.free / 1024**3,
              "disk_total_gib": disk.total / 1024**3,
              "training_tail": training_tail,
              "rolling_checkpoint_gib": (rolling_checkpoint.stat().st_size / 1024**3
                                          if rolling_checkpoint.is_file() else None),
              "archived_checkpoint_count": len(archives)}
    staged = run_dir / "VM_STATUS.json.tmp"
    staged.write_text(json.dumps(status, indent=2), encoding="utf-8")
    staged.replace(run_dir / "VM_STATUS.json")
    files = [run_dir / name for name in ("VM_STATUS.json", "manifest.json", "training.jsonl",
                                           "snapshots.jsonl", "summary.json", "q_fit.jsonl",
                                           "risk_fit.jsonl")
             if (run_dir / name).is_file()]
    subprocess.run(["rsync", "-aR", "-e", ssh,
                    *(str(path.relative_to(run_dir.parent)) for path in files), destination],
                   cwd=run_dir.parent, check=True)


def publish(run_dir, host, port, key, user, destination_path):
    ssh = f"ssh -i {key} -p {port} -o BatchMode=yes -o StrictHostKeyChecking=yes"
    destination = f"{user}@{host}:{destination_path}"
    sync_status(run_dir, ssh, destination)
    for snapshot in sorted((run_dir / "snapshots").glob("*")):
        if not (snapshot / "READY.json").is_file() or (snapshot / "TRANSFER_SENT.json").exists():
            continue
        policies = {}
        files = [snapshot / "READY.json"]
        for directory in sorted(snapshot.iterdir()):
            if directory.name != "average_policy":
                continue
            if not directory.is_dir():
                continue
            metadata, blobs = directory / "metadata.json", directory / "blobs.npz"
            if metadata.is_file() and blobs.is_file():
                json.loads(metadata.read_text(encoding="utf-8"))
                with zipfile.ZipFile(blobs) as archive:
                    bad_entry = archive.testzip()
                if bad_entry is not None:
                    raise ValueError(f"Corrupt saved policy entry: {blobs}:{bad_entry}")
                policies[directory.name] = {"metadata.json": sha256(metadata), "blobs.npz": sha256(blobs)}
                files.extend((metadata, blobs))
        if not policies:
            raise ValueError(f"READY snapshot has no saved policy: {snapshot}")
        manifest = {"source_run": run_dir.name, "snapshot": snapshot.name,
                    "created_utc": datetime.now(timezone.utc).isoformat(), "policies": policies}
        marker = snapshot / "TRANSFER_COMPLETE.json"
        marker.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        relative = [str(path.relative_to(run_dir.parent)) for path in files]
        subprocess.run(["rsync", "-aR", "--partial", "-e", ssh, *relative, destination],
                       cwd=run_dir.parent, check=True)
        subprocess.run(["rsync", "-aR", "-e", ssh,
                        str(marker.relative_to(run_dir.parent)), destination],
                       cwd=run_dir.parent, check=True)
        (snapshot / "TRANSFER_SENT.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"published {run_dir.name}/{snapshot.name}: {', '.join(policies)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--host", default="ssh9.vast.ai")
    parser.add_argument("--port", type=int, default=16196)
    parser.add_argument("--key", type=Path, default=Path("/root/.ssh/liars_policy_sync_ed25519"))
    parser.add_argument("--user", default="policy-sync")
    parser.add_argument("--destination-path", default=".")
    parser.add_argument("--interval", type=float, default=60)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--stop-when-training-complete", action="store_true")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve(strict=True)
    while True:
        try:
            publish(run_dir, args.host, args.port, args.key, args.user, args.destination_path)
        except Exception as error:
            if args.once:
                raise
            print(f"policy delivery failed; retrying: {error}", flush=True)
        if args.once:
            return
        if args.stop_when_training_complete:
            summary_path = run_dir / "summary.json"
            if summary_path.is_file():
                status = json.loads(summary_path.read_text(encoding="utf-8")).get("status")
                ready = list((run_dir / "snapshots").glob("*/READY.json"))
                if status in {"max_training_minutes", "max_iterations", "complete"} and all(
                    (marker.parent / "TRANSFER_SENT.json").is_file() for marker in ready
                ):
                    return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
