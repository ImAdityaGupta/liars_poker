"""Close a paused third-decision meta round after its new roots are complete."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_cfr69_sparse_third_snapshot import build


def plan(stage: Path, expected_processed: int) -> tuple[dict, dict]:
    status = json.loads((stage / "status.json").read_text(encoding="utf-8"))
    processed = len(status["roots"])
    if processed != expected_processed:
        raise ValueError(f"Expected {expected_processed} completed roots, found {processed}")
    if status.get("state") not in {"error", "complete_early"}:
        raise ValueError(f"Round is not stopped after an error: {status.get('state')}")
    new_done = sum(bool(row["new"]) for row in status["roots"])
    new_target = len(status["new_roots"])
    if new_done != new_target:
        raise ValueError(f"Only {new_done}/{new_target} new roots were processed")
    first = json.loads((Path(status["start_sparse"]) / "metadata.json").read_text(
        encoding="utf-8"))
    known = {tuple(item["root"]): Path(item["artifact"])
             for item in first["sources"]}
    for row in status["roots"]:
        if row["accepted"]:
            known[tuple(row["root"])] = Path(row["artifact"])
    selected = new_target + len(status["refreshed_roots"])
    summary = {"processed": processed, "new_processed": new_done,
               "selected": selected, "skipped_saved_refreshes": selected - processed,
               "saved_roots": len(known)}
    return status, {"summary": summary, "known": known}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--expected-processed", type=int, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    status, data = plan(args.stage, args.expected_processed)
    summary, known = data["summary"], data["known"]
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    final = args.stage / "snapshots" / "final"
    if not (final / "metadata.json").exists():
        build(args.snapshot, [known[root] for root in sorted(known)], final)
    metadata = json.loads((final / "metadata.json").read_text(encoding="utf-8"))
    if metadata["third_roots"] != len(known):
        raise ValueError("Final snapshot has the wrong root count")
    status.update({"state": "complete_early", "processed": summary["processed"],
                   "remaining": 0, "selected_total": summary["selected"],
                   "skipped_saved_refreshes": summary["skipped_saved_refreshes"],
                   "saved_roots": summary["saved_roots"],
                   "latest_snapshot": str(final), "final_snapshot": str(final)})
    status.pop("error", None)
    path = args.stage / "status.json"
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
    temp.replace(path)
    print(json.dumps({**summary, "final_snapshot": str(final)}, indent=2))


if __name__ == "__main__":
    main()
