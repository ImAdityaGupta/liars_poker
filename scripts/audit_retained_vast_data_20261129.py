"""Read-only inventory for the 29 November rental review; never starts jobs.

The migration mode checks existence and sizes, not a new full-content hash.
It can run over SSH stdin so no code needs copying onto an active machine.
"""
import collections
import json
from pathlib import Path
import shutil
import sys


def summarize(entries):
    groups = collections.defaultdict(lambda: {"files": 0, "bytes": 0})
    for name, info in entries.items():
        parts = name.split("/")
        key = "/".join(parts[:2]) if len(parts) > 1 else parts[0]
        groups[key]["files"] += 1
        groups[key]["bytes"] += info["bytes"]
    return sorted((dict(path=k, **v) for k, v in groups.items()),
                  key=lambda r: -r["bytes"])


def main(mode):
    if mode == "gpu_a":
        root = Path("/root/liars_poker")
        entries = {}
        inodes = set()
        physical = 0
        for p in (root/"artifacts").rglob("*"):
            if p.is_file() and not p.is_symlink():
                st = p.stat()
                entries[p.relative_to(root).as_posix()] = dict(bytes=st.st_size,
                    mtime=st.st_mtime, inode=st.st_ino, device=st.st_dev)
                key = (st.st_dev, st.st_ino)
                if key not in inodes:
                    physical += st.st_blocks * 512
                    inodes.add(key)
        print(json.dumps(dict(check="read_only_file_metadata", root=str(root),
            free_gib=shutil.disk_usage(root).free/2**30, physical_gib=physical/2**30,
            groups=summarize(entries), files=entries), indent=2))
    elif mode == "migration":
        root = Path("/root/liars_poker")
        manifest = json.loads(Path("/root/pbs_full_migration_20261117/manifest.json").read_text())
        missing, resized, present = {}, {}, {}
        for name, info in manifest["files"].items():
            path = root / name
            if not path.is_file():
                missing[name] = info
            elif path.stat().st_size != info["bytes"]:
                resized[name] = info
            else:
                present[name] = info
        print(json.dumps(dict(check="existence_and_size_only", total=len(manifest["files"]),
            present=len(present), missing=len(missing), resized=len(resized),
            missing_groups=summarize(missing),
            resized_groups=summarize(resized),
            missing_important=[x for x in missing if any(t in x for t in
                ("checkpoint", "model_slot", "manifest", "snapshot", "final_policy"))][:80],
            old_A_paths=[x for x in manifest["files"] if "strong_A" in x or "hybrid34" in x][:30]), indent=2))
    elif mode == "a4000":
        root = Path("/root/beating_fixed_data")
        entries = {}
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                entries[p.relative_to(root).as_posix()] = dict(bytes=p.stat().st_size)
        print(json.dumps(dict(groups=summarize(entries),
            largest=sorted((dict(path=k, **v) for k, v in entries.items()),
                           key=lambda r: -r["bytes"])[:24],
            recent_models=sorted((dict(path=k, bytes=v["bytes"], mtime=(root/k).stat().st_mtime)
                for k,v in entries.items() if k.startswith("models/")),
                key=lambda r: -r["mtime"])[:12]), indent=2))
    else:
        root = Path.cwd()
        manifest = json.loads((root/"artifacts/pbs_migration_20261117/manifest.json").read_text())
        audit = json.loads((root/"artifacts/pbs_strong_timing_20261112/A/storage_audit.json").read_text())
        print(json.dumps(dict(free_gib=shutil.disk_usage(root).free/2**30,
            old_B_groups=summarize(manifest["files"]),
            A_retained=[{k:r.get(k) for k in ("name", "keep", "checkpoints", "best_saved_score")}
                        for r in audit["runs"]],
            A_related_migrated=[dict(path=k, **v) for k,v in manifest["files"].items()
                if "strong_A" in k or "hybrid34" in k or "A011.pt" in k][:45]), indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else "local")
