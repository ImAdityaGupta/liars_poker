"""Reserve room for atomic solve saves, including the temporary replacement."""
import shutil
from pathlib import Path


def solve_save_budget(solver, baseline, export_path=None, free_bytes=None):
    tensors = [*solver.regret, *solver.average, solver.menu]
    checkpoint_bytes = sum(t.numel()*t.element_size() for t in tensors)
    # Torch archive headers/RNG are small; leave an explicit serialization margin.
    required = checkpoint_bytes + 256*2**20 + 8*2**30
    if export_path is not None and not (Path(export_path)/'READY.json').exists():
        # Include an entire temporary policy even if an incomplete export exists.
        from liars_poker.training.prefix_storage import prefix_bytes
        # Include component payloads, not only their small manifest.
        required += max(prefix_bytes(baseline), sum(t.numel()*t.element_size() for t in solver.average))
    if free_bytes is None:
        free_bytes = shutil.disk_usage(baseline).free
    return dict(ok=free_bytes >= required, required_bytes=required,
                free_bytes=free_bytes, checkpoint_bytes=checkpoint_bytes)
