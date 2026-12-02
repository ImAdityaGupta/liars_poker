"""Read only the tiny plain metadata and NumPy header; never import torch."""
import io,json,pickle,zipfile
from pathlib import Path
import numpy as np,psutil

class PlainUnpickler(pickle.Unpickler):
    def find_class(self,module,name):raise ValueError('Metadata must contain plain data only')

def manifest(path):
    with zipfile.ZipFile(path) as z:
        p=next(n for n in z.namelist() if n.endswith('/data.pkl'))
        return PlainUnpickler(io.BytesIO(z.read(p))).load()

if __name__=='__main__':
    p=Path('artifacts/pbs_six_frontier_20261201/reference_hybrid152k/average_policy')
    m=manifest(p/'hybrid_prefix.pt')
    with np.load(p/'blobs.npz') as f:arrays={k:list(f[k].shape) for k in f.files}
    print(json.dumps(dict(manifest=m,arrays=arrays,available_gib=psutil.virtual_memory().available/2**30),indent=2))
