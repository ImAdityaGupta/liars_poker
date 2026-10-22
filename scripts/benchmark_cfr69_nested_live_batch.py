"""Measure live-regret nested CFR batches after loading the 69-claim table once."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.run_cfr69_nested_table_first import NestedTableCFR


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--table", type=Path, required=True)
    ap.add_argument("--sizes", nargs="+", type=int, default=[512,2048,4096,8192])
    args=ap.parse_args()
    started=time.perf_counter()
    s=NestedTableCFR(args.blueprint,args.table,731)
    print(json.dumps({"setup_seconds":time.perf_counter()-started}),flush=True)
    s.iteration=1
    s.p1_batch(64);s.p2_batch(64)
    for index,count in enumerate(args.sizes,2):
        s.iteration=index
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize();at=time.perf_counter()
        p1=s.p1_batch(count)
        torch.cuda.synchronize();middle=time.perf_counter()
        p2=s.p2_batch(count)
        torch.cuda.synchronize();end=time.perf_counter()
        print(json.dumps({"batch":count,"p1_seconds":middle-at,
                          "p2_seconds":end-middle,"total_seconds":end-at,
                          "roots_per_second":count/(end-at),
                          "peak_gpu_gib":torch.cuda.max_memory_allocated()/2**30,
                          "p1_leaves":p1["leaf_rows"],"p2_menus":p2["menu_nodes"]}),
              flush=True)


if __name__=="__main__":
    main()
