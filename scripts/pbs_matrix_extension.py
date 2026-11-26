"""Frozen November 16 candidates and isolated historical matrix opponents."""
import contextlib
import hashlib
import importlib
import json
from pathlib import Path
import re
import tarfile
import sys

import torch
from scripts.pbs_call_depth import CallDepthSearch
from scripts.pbs_dense_collection import DenseDataSearch
from scripts.pbs_half_call_baseline import HalfCallValue

ROOT = Path('artifacts/pbs_matrix_extension_20261116')
TRAIN = Path('artifacts/pbs_dense_data_20261116')
OLD = Path('artifacts/pbs_pairwise_matrix_20261113')
REPORT = Path('docs/experiments/showdown_rank6/2026-11-16_20-45-00_5v5_baseline_neural_matrix_extension.md')
CANDIDATES = ('CALL4', 'HALF0', 'N006')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_legacy():
    """Namespace-isolate the archived solver files; never overwrite live code.

    Dependencies absent from the historical source archive are copied from
    the current checkout, and their hashes are explicitly recorded.
    """
    package = ROOT/'private_source'/'matrix_legacy'
    package.mkdir(parents=True, exist_ok=True)
    archive = OLD/'B'/'source.tar.gz'
    sources = {p.name: p.read_bytes() for p in Path('scripts').glob('*.py')}
    frozen = {}
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            if member.isfile() and member.name.startswith('scripts/') and member.name.endswith('.py'):
                frozen[Path(member.name).name] = tar.extractfile(member).read()
    sources.update(frozen)
    panel = json.loads((OLD/'canonical_panel.json').read_text())
    for name in ('pbs_broad_avg.py', 'pbs_strong_search.py', 'pbs_seat_search.py',
                 'pbs_fixed_seat.py', 'pbs_representation_runtime.py'):
        assert hashlib.sha256(frozen[name]).hexdigest() == panel['source_hashes_at_planning'][name], name
    for name, content in sources.items():
        source = re.sub(r'\bscripts\.', 'matrix_legacy.', content.decode('utf-8-sig'))
        (package/name).write_text(source, encoding='utf8')
    (package/'__init__.py').write_text('', encoding='utf8')
    sys.path.insert(0, str(package.parent.resolve()))
    return dict(archive_sha256=sha(archive), archived_modules=sorted(frozen),
                source_sha256={name: hashlib.sha256(content).hexdigest() for name, content in sources.items()})


class ScheduledAgent:
    """Keep each agent's budget/precision independent of the pair evaluator."""
    def __init__(self, search, updates, precision='highest'):
        self.search, self.updates, self.precision = search, updates, precision

    def __getattr__(self, name):
        return getattr(self.search, name)

    @contextlib.contextmanager
    def mode(self):
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(self.precision)
        try: yield
        finally: torch.set_float32_matmul_precision(old)

    def budget(self, last, unused):
        return self.search.budget(last, self.updates) if hasattr(self.search, 'budget') else self.updates

    def batch(self, last, actor):
        return self.search.batch(last, actor) if hasattr(self.search, 'batch') else self.search.cap(last)

    def solve(self, last, actor, x, y, unused, *args, **kwargs):
        with self.mode():
            if isinstance(self.search, CallDepthSearch):
                return self.search._engine(last, actor, len(x)).run(x, y, self.updates, *args, **kwargs)
            return self.search.solve(last, actor, x, y, self.updates, *args, **kwargs)

    def stream_opening(self, draws, unused, callback, **kwargs):
        with self.mode():
            return self.search.stream_opening(draws, self.updates, callback, **kwargs)

    def stream_blocks(self, last, actor, x, y, unused, draws, callback):
        with self.mode():
            return self.search.stream_blocks(last, actor, x, y, self.updates, draws, callback)


def make_agent(tag, d, t, c, refs, smoke=False):
    count = 4 if smoke else 512
    if tag == 'CALL4':
        return ScheduledAgent(CallDepthSearch(d, t, depth=4), count)
    if tag in ('HALF0', 'N006'):
        net = HalfCallValue(d, t, c).eval()
        if tag == 'N006':
            state = torch.load(ROOT/'model_f0006.pt', map_location='cpu', weights_only=False)
            assert set(state['model']) == set(dict(net.named_parameters()))
            net.load_state_dict(state['model'], strict=False)
            net.zero_residual = False
        else:
            with torch.no_grad():
                net.trunk[-1].weight.zero_(); net.trunk[-1].bias.zero_()
            net.zero_residual = True
        search = DenseDataSearch(d, t, net, refresh=4, batches=(8,16,64), adaptive=True,
            batch_tuning={'2:20':4,'2:36':16,'4:49':64}, opening_updates=count,
            terminal_updates=count, deep_updates=count)
        return ScheduledAgent(search, count)
    legacy = importlib.import_module('matrix_legacy.run_pbs_pairwise_matrix')
    with torch.no_grad():
        search = legacy.build_search(tag, d, t, c, refs)
    return ScheduledAgent(search, 4 if smoke else 4096, 'high')
