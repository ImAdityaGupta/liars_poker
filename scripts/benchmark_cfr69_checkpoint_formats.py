from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import torch


def timed(action):
    start = time.perf_counter()
    result = action()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="checkpoint_formats_", dir=args.checkpoint.parent) as directory:
        temporary = Path(directory)
        restored_path = temporary / "restored.pt"
        def decompress_gzip(source_path):
            with gzip.open(source_path, "rb") as source, restored_path.open("wb") as output:
                shutil.copyfileobj(source, output)
        _, source_decompress_s = timed(lambda: decompress_gzip(args.checkpoint))
        state, source_load_s = timed(lambda: torch.load(restored_path, map_location="cpu", weights_only=False))
        restored_path.unlink()
        expected_iteration = state["experiment_progress"]["iteration"]
        rows = []

        raw = temporary / "checkpoint.pt"
        _, write_s = timed(lambda: torch.save(state, raw))
        restored, read_s = timed(lambda: torch.load(raw, map_location="cpu", weights_only=False))
        if restored["experiment_progress"]["iteration"] != expected_iteration:
            raise ValueError("Raw checkpoint round-trip failed")
        del restored
        rows.append({"format": "raw", "write_s": write_s, "read_s": read_s,
                     "size_bytes": raw.stat().st_size})

        packed = temporary / "checkpoint.pt.gz"
        def write_gzip():
            with gzip.open(packed, "wb", compresslevel=1) as output:
                torch.save(state, output)
        _, write_s = timed(write_gzip)
        _, decompression_s = timed(lambda: decompress_gzip(packed))
        restored, load_s = timed(lambda: torch.load(restored_path, map_location="cpu", weights_only=False))
        if restored["experiment_progress"]["iteration"] != expected_iteration:
            raise ValueError("Gzip checkpoint round-trip failed")
        del restored
        rows.append({"format": "gzip-1", "write_s": write_s, "read_s": decompression_s + load_s,
                     "decompress_s": decompression_s,
                     "size_bytes": packed.stat().st_size})
        packed.unlink()
        restored_path.unlink()

        for level in (1, 3):
            packed = temporary / f"checkpoint.pt.zst.{level}"
            _, compression_s = timed(lambda: subprocess.run(
                ["zstd", "-q", f"-{level}", "-T4", "--force", str(raw), "-o", str(packed)], check=True))
            _, decompression_s = timed(lambda: subprocess.run(
                ["zstd", "-q", "-d", "--force", str(packed), "-o", str(restored_path)], check=True))
            restored, load_s = timed(lambda: torch.load(restored_path, map_location="cpu", weights_only=False))
            if restored["experiment_progress"]["iteration"] != expected_iteration:
                raise ValueError("Zstd checkpoint round-trip failed")
            del restored
            rows.append({"format": f"zstd-{level}-T4", "write_s": rows[0]["write_s"] + compression_s,
                         "compress_s": compression_s, "read_s": decompression_s + load_s,
                         "decompress_s": decompression_s, "size_bytes": packed.stat().st_size})
            packed.unlink()
            restored_path.unlink()

    report = {"source": str(args.checkpoint), "iteration": expected_iteration,
              "source_decompress_s": source_decompress_s, "source_load_s": source_load_s, "rows": rows}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
