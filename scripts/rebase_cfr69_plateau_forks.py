from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[1] / "artifacts"
ARMS = ("D24", "D10", "D2M")


def move_if_present(source: Path, destination: Path) -> None:
    if source.exists():
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        print(f"quarantined {source} -> {destination}", flush=True)


def trainer() -> None:
    run_root = ROOT / "cfr69_plateau_forks_20261016"
    if not (run_root / "PAUSE").exists():
        raise RuntimeError("Pause the trainer before rebasing forks")
    status = json.loads((run_root / "screen_status.json").read_text())
    if status.get("status") != "paused":
        raise RuntimeError(f"Trainer is not paused: {status.get('status')}")
    source = run_root / "D"
    summary = json.loads((source / "summary.json").read_text())
    progress = json.loads((source / "controller_state.json").read_text())
    if summary.get("iteration") != 33000 or progress.get("iteration") != 33000:
        raise RuntimeError("D must have an iteration-33000 checkpoint and summary")
    checkpoint = source / "latest_checkpoint.pt.zst"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    pinned = ROOT / "cfr69_plateau_D_33000_source"
    pinned.mkdir(exist_ok=True)
    pinned_checkpoint = pinned / checkpoint.name
    if not pinned_checkpoint.exists():
        os.link(checkpoint, pinned_checkpoint)
    if not os.path.samefile(checkpoint, pinned_checkpoint):
        raise RuntimeError("Pinned source differs from D's 33000 checkpoint")
    for name in ("manifest.json", "controller_state.json", "summary.json"):
        destination = pinned / name
        if not destination.exists():
            shutil.copy2(source / name, destination)
    quarantine = ROOT / "cfr69_plateau_wrong_source_20261016"
    for arm in ARMS:
        move_if_present(run_root / arm, quarantine / "trainer" / arm)
        for archive in run_root.glob(f"policy_upload_{arm}_*.tar.gz"):
            move_if_present(archive, quarantine / "uploads" / archive.name)
    ledger = run_root / "published.json"
    if ledger.exists():
        published = json.loads(ledger.read_text())
        retained = [name for name in published if not name.startswith(tuple(f"{arm}/" for arm in ARMS))]
        temporary = ledger.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(retained, indent=2))
        temporary.replace(ledger)
        print(f"removed {len(published) - len(retained)} stale publication entries", flush=True)
    move_if_present(run_root / "depth1_results.json", quarantine / "depth1_results.json")
    print(f"pinned D checkpoint at iteration 33000: {pinned_checkpoint}", flush=True)


def evaluator() -> None:
    eval_root = ROOT / "cfr69_lr_screen_eval"
    quarantine = ROOT / "cfr69_plateau_wrong_source_eval_20261016"
    for arm in ARMS:
        move_if_present(eval_root / "incoming" / arm, quarantine / "incoming" / arm)
        move_if_present(eval_root / "depth1_call" / arm, quarantine / "depth1_call" / arm)
        for archive in eval_root.glob(f"policy_upload_cfr69_plateau_forks_20261016_{arm}_*.tar.gz"):
            move_if_present(archive, quarantine / "uploads" / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("trainer", "evaluator"))
    args = parser.parse_args()
    trainer() if args.role == "trainer" else evaluator()
