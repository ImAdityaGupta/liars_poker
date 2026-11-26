"""Verify the compact local panel models and write the proposed fixed manifest.

Read-only with respect to policies. Does not launch evaluations or touch VMs.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import torch


def main(a):
    root = Path(a.root)
    definitions = [
        ("L030", 30, "8257b67400c31dd2f90a13844e4623c057cbd821f1c703c5dc2b1754fa4d075a",
         "pbs55_seat_B_20261110", "two-ply throughout; 4096 updates; refresh4"),
        ("A011", 11, "a88dc90d0f475195c3875d3bfaec12e58c20e1e29b3f97bfe01ccfb1238629ca",
         "pbs_strong_A_20261112", "4-ply opening; broad adaptive2/3/4; 4096/2048/512 updates; refresh4"),
        ("B005", 5, "60ef7f8eda6da8441a21cda8a3b7c6b3679f4e69366b023c3080205d161687c3",
         "pbs_strong_B_20261112", "4-ply opening; selective2+2; 4096/2048/512 updates; H152 proposal; refresh4"),
    ]
    policies = {}
    for label, round_number, expected, run, deployment in definitions:
        path = root/"models"/(label+".pt")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == expected, (label, "hash differs")
        state = torch.load(path, map_location="cpu", weights_only=False)
        assert state["round"] == round_number, (label, "wrong embedded round")
        policies[label] = dict(id=label, run=run, training_round=round_number,
            local_model=str(path), sha256=digest, bytes=path.stat().st_size,
            deployment=deployment, snapshot_config=state.get("config"),
            model_config=state.get("model_config"), sampling="linear private iterate and matching average-belief handoff")
        del state
    hybrids = {"H074": {}, "H152": {}}
    for source in (root/"hybrid_hashes.txt", root/"hybrid_component_hashes.txt"):
        for line in source.read_text(encoding="utf-8-sig").splitlines():
            match = re.fullmatch(r"([a-f0-9]{64})\s+(.+)", line.strip())
            if not match:
                continue
            digest, fullpath = match.groups()
            label = "H074" if "/00074000i/" in fullpath else "H152"
            relative = fullpath.split("/average_policy/", 1)[1]
            hybrids[label][relative] = digest
    for label, hashes in hybrids.items():
        assert len(hashes) == 7, (label, hashes)
        policies[label] = dict(id=label, training_updates=74000 if label=="H074" else 152000,
            online_cfr_updates=0, component_sha256=hashes,
            deployment="published averaged hybrid policy including prefix tables and neural suffix")
    cells = [
        ("H074","H152",0,1048576,"ordinary_tensor_games"),
        ("L030","H074",512,512,"integrated_public_trajectories"),
        ("L030","H152",0,512,"integrated_public_trajectories"),
        ("A011","H074",0,512,"integrated_public_trajectories"),
        ("A011","H152",128,512,"integrated_public_trajectories"),
        ("B005","H074",0,256,"integrated_public_trajectories"),
        ("B005","H152",128,512,"integrated_public_trajectories"),
        ("A011","L030",0,256,"integrated_public_trajectories"),
        ("B005","L030",0,256,"integrated_public_trajectories"),
        ("A011","B005",0,256,"integrated_public_trajectories"),
    ]
    matches = [dict(first=x, second=y, existing_per_seat=old, final_per_seat=n,
                    new_per_seat=n-old, sample_unit=unit) for x,y,old,n,unit in cells]
    assert sum(m["new_per_seat"] for m in matches if m["sample_unit"]=="integrated_public_trajectories") == 2816
    scripts = ("pbs_broad_avg.py", "pbs_strong_search.py", "pbs_selective_search.py",
               "pbs_seat_search.py", "pbs_fixed_seat.py", "pbs_representation_runtime.py",
               "pbs_broad_eval.py", "pbs69_claim_order_eval.py", "pbs_match_controls.py",
               "pbs_hybrid_rollout_controls.py")
    result = dict(status="proposed; no production matches launched", policies=policies, matches=matches,
        game="six ranks, four suits, five cards each, 69 claims, 246 rank-count hands each",
        new_rollout_baseline_samples=4096, retained_baseline_samples=1024,
        existing_coefficients="independent B30 pilot; frozen before scored pools",
        source_hashes_at_planning={name: hashlib.sha256((Path("scripts")/name).read_bytes()).hexdigest() for name in scripts})
    (root/"canonical_panel.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(dict(verified_models={k:dict(round=v.get("training_round"),bytes=v.get("bytes"),
        training_updates=v.get("training_updates"),inputs=(v.get("snapshot_config") or {}).get("inputs")) for k,v in policies.items()},
        matchups=len(matches),new_public_trajectories_both_seats=5632,launched=False),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",default="artifacts/pbs_pairwise_plan_20261113")
    main(parser.parse_args())
