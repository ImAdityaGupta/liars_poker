"""Compare exact FP32 and TF32-capable grouped leaf rollouts on the 5090."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.benchmark_cfr69_grouped_leaf_rollouts import grouped_first_rollout


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint",type=Path,required=True)
    ap.add_argument("--j-policy",type=Path,required=True)
    ap.add_argument("--reps",type=int,default=16)
    args=ap.parse_args()
    torch.set_num_threads(1)
    engines={"B":BatchedOpeningRollout(str(args.blueprint),"cuda"),
             "J":BatchedOpeningRollout(str(args.blueprint),"cuda",opponent=str(args.j_policy))}
    _,spec=load_policy(str(args.blueprint))
    pairs,_=deal_distribution(spec,engines["B"].hands)
    h0=np.repeat(pairs[:,0].astype(np.uint8),args.reps)
    h1=np.repeat(pairs[:,1].astype(np.uint8),args.reps)
    uniforms=torch.rand((len(h0),69),device="cuda",generator=torch.Generator(device="cuda").manual_seed(37))
    records=[]
    for name,engine in engines.items():
        for triple in ((0,10,20),(5,30,55),(40,60,67)):
            result={}
            for precision in ("highest","high"):
                torch.set_float32_matmul_precision(precision)
                grouped_first_rollout(engine,h0,h1,triple,uniforms)
                torch.cuda.synchronize()
                start=time.perf_counter()
                value=grouped_first_rollout(engine,h0,h1,triple,uniforms)
                torch.cuda.synchronize()
                result[precision]={"seconds":time.perf_counter()-start,"value":value}
            difference=np.abs(result["highest"]["value"]-result["high"]["value"])
            row={"policy":name,"triple":triple,"reps":args.reps,
                 "highest_seconds":result["highest"]["seconds"],
                 "high_seconds":result["high"]["seconds"],
                 "mean_abs_difference":float(difference.mean()),
                 "max_abs_difference":float(difference.max()),
                 "fraction_over_1e-3":float(np.mean(difference>1e-3))}
            print(json.dumps(row),flush=True)
            records.append(row)
    print(json.dumps({"mean_highest_seconds":float(np.mean([x["highest_seconds"] for x in records])),
                      "mean_high_seconds":float(np.mean([x["high_seconds"] for x in records]))}),flush=True)


if __name__=="__main__":
    main()
