"""Package local M10 inputs; never performs compute-heavy training locally."""
from pathlib import Path
import tarfile
import numpy as np
root=Path(__file__).resolve().parents[1]
folder=root/'artifacts/mu_release_inputs'
with np.load(folder/'m10_attacker.npz') as a:
    np.savez_compressed(folder/'m10_first_only.npz',first_one=a['first_one'])
with tarfile.open(folder/'inputs.tar.gz','w:gz',compresslevel=1) as tar:
    prefix=root/'artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000'
    for p in prefix.iterdir():
        if p.is_file():tar.add(p,arcname=p.relative_to(root),recursive=False)
    tar.add(folder/'m10_first_only.npz',arcname='artifacts/cfr69_mu_meta_20261026/release_comparison/m10_attacker.npz')
print((folder/'inputs.tar.gz').stat().st_size)
