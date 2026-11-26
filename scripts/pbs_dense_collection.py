"""Large ordinary-PBS collection with short dense solves and sparse refinement.

All actions remain legal. A frozen teacher supplies leaf predictions for a
whole collection cycle. Student fitting callbacks never mutate that teacher.
"""
import time
from collections import Counter

import torch

from scripts.pbs_broad_collection import advance
from scripts.pbs_current_half_learning import CurrentHalfSearch
from scripts.pbs18_block_learning import row, draw_iterations
from scripts.pbs55_query_learning import concatenate, subset
from scripts.pbs_protected_supervision import public_validation


class DenseDataSearch(CurrentHalfSearch):
    def __init__(self, *args, terminal_updates=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.terminal_updates = terminal_updates

    def budget(self, last, updates):
        if last < 0:
            return self.opening_updates
        return max(updates, self.terminal_updates) if self.terminal(last) else updates


def counts(data):
    hs = [int(lo) | (int(hi) << 62) for lo, hi in
          zip(data['history_lo'].tolist(), data['history_hi'].tolist())]
    return {'rows': len(hs), 'by_ply': dict(sorted(Counter(h.bit_count() for h in hs).items())),
            'refined': int(data['refined'].sum()) if 'refined' in data else 0}


def new_collection(seed):
    return dict(schema=1, stage='opening', pending={}, seconds=0., opening_seconds=0.,
                solved_rows=0, refined_rows=0, groups=0, fallbacks=0, impossible_joint=0,
                refine_rng=torch.Generator().manual_seed(seed).get_state())


@torch.no_grad()
def collect_large(search, state, *, episodes, updates, opening_updates,
                  refine_fraction, refine_updates, on_group, checkpoint, log,
                  path_batch=128, should_pause=lambda: False):
    """Checkpoint at completed public groups; ordinary labels are the sole target source.

    `on_group` consumes detached CPU records and may fit a separate student.
    `checkpoint` also persists all RNG states; no game is resumed mid-block.
    Pending descendants are CPU tensors, keeping collection memory bounded.
    """
    assert state['schema'] == 1
    device = search.d.device
    rng = torch.Generator(); rng.set_state(state['refine_rng'])

    def enqueue(child):
        state['fallbacks'] += child['fallbacks']
        state['impossible_joint'] += child['impossible_joint']
        cpu = {k: child[k].detach().cpu() for k in ('last', 'actor', 'x', 'y', 'history_lo', 'history_hi')}
        for claim, actor in sorted(set(zip(cpu['last'].tolist(), cpu['actor'].tolist()))):
            ids = ((cpu['last'] == claim) & (cpu['actor'] == actor)).nonzero().flatten()
            state['pending'].setdefault((claim, actor), []).append(
                {k: cpu[k][ids] for k in ('x', 'y', 'history_lo', 'history_hi')})

    if state['stage'] == 'opening':
        started = time.perf_counter()
        root = search.d.new_full((1, len(search.d)), 1 / len(search.d))
        draws = draw_iterations(episodes, opening_updates, device)
        tree = search.tree(-1, 0)

        def observer(ids, p, belief):
            for chunk in ids.split(path_batch):
                n = len(chunk)
                enqueue(advance(tree, p.expand(n, -1, -1), root.expand(n, -1), root.expand(n, -1),
                                None if belief is None else belief.expand(n, -1, -1)))

        # No root value label: the deployed four-ply opening never queries V at ply zero.
        search.stream_opening(draws, opening_updates, observer, values=False, log=log)
        state['opening_seconds'] = time.perf_counter() - started
        state['seconds'] += state['opening_seconds']
        state['stage'] = 'groups'
        search.clear()
        log(kind='collection_opening_complete', episodes=episodes,
            pending_roots=sum(len(p['x']) for parts in state['pending'].values() for p in parts),
            seconds=state['opening_seconds'])
        checkpoint()

    while state['pending']:
        if should_pause():
            checkpoint(); return False
        last, actor = min(state['pending'])
        parts = state['pending'].pop((last, actor))
        data = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
        del parts
        n = len(data['x']); batch = search.batch(last, actor)
        count = search.budget(last, updates)
        draws = draw_iterations(n, count, device)
        records = []; began = time.perf_counter()
        for begin in range(0, n, batch):
            end = min(n, begin + batch)
            x, y = (data[k][begin:end].to(device) for k in ('x', 'y'))
            histories = [int(lo) | (int(hi) << 62) for lo, hi in
                         zip(data['history_lo'][begin:end].tolist(), data['history_hi'][begin:end].tolist())]
            search.set_histories(histories)
            result = search.solve(last, actor, x, y, count, draws[begin:end], values=True)
            tree = result.get('forest', search.tree(last, actor))
            record = row(tree, x, y, result['values'])
            record.update(history_lo=data['history_lo'][begin:end], history_hi=data['history_hi'][begin:end])
            record['teacher_updates'] = torch.full((end-begin,), count, dtype=torch.long)
            record['refined'] = torch.zeros(end-begin, dtype=torch.bool)
            records.append(record)
            enqueue(advance(tree, result['sampled_policy'], x, y, result.get('belief_policy'), histories))
            log(kind='collection_batch', last=last, actor=actor, batch=end-begin,
                completed=end, total=n, updates=count, seconds=time.perf_counter()-began)
        labels = concatenate(records); del records
        cheap_seconds = time.perf_counter() - began
        # Sampling is independent of traversal RNG. Replace targets on the SAME PBS;
        # never append a duplicate with contradictory weak/strong labels.
        ids = (torch.rand(n, generator=rng) < refine_fraction).nonzero().flatten()
        state['refine_rng'] = rng.get_state()
        tick = time.perf_counter()
        if len(ids):
            search.clear()
            strong_count = max(refine_updates, count)
            for chunk in ids.split(batch):
                x, y = (data[k][chunk].to(device) for k in ('x', 'y'))
                result = search.solve(last, actor, x, y, strong_count, values=True)
                for seat in (0, 1): labels[f'v{seat}'][chunk] = result['values'][seat].cpu()
                labels['teacher_updates'][chunk] = strong_count
                labels['refined'][chunk] = True
        refinement_seconds = time.perf_counter() - tick
        search.clear()
        # Last-claim-only forced-CALL rows need no network training.
        labels = subset(labels, labels['last'] < search.t.shape[-1]-1)
        state['seconds'] += time.perf_counter() - began
        state['solved_rows'] += len(labels['last'])
        state['refined_rows'] += int(labels['refined'].sum())
        state['groups'] += 1
        on_group(labels)
        log(kind='collection_group_complete', last=last, actor=actor, roots=n, batch=batch,
            updates=count, cheap_seconds=cheap_seconds, refinement_seconds=refinement_seconds,
            cumulative_rows=state['solved_rows'], refined_rows=state['refined_rows'],
            pending_roots=sum(len(p['x']) for parts in state['pending'].values() for p in parts))
        checkpoint()
    state['stage'] = 'complete'; checkpoint()
    return True


class OrdinaryReplay:
    """Half recent / half reservoir retention; uniform row weight in each fold."""
    fields = ('last', 'actor', 'x', 'y', 'v0', 'v1', 'count', 'history_lo', 'history_hi',
              'teacher_updates', 'refined', 'birth', 'validation', 'priority')

    def __init__(self, capacity=200000, seed=1):
        self.capacity = capacity; self.data = None
        self.rng = torch.Generator().manual_seed(seed)

    def add(self, labels, cycle):
        n = len(labels['last'])
        if not n: return
        d = {k: labels[k].detach().cpu() for k in self.fields if k in labels}
        d.update(birth=torch.full((n,), cycle, dtype=torch.long), validation=public_validation(d),
                 priority=torch.rand(n, generator=self.rng))
        self.data = d if self.data is None else concatenate([self.data, d])
        n = len(self.data['last'])
        if n > self.capacity:
            recent = self.capacity // 2; old = n-recent
            ids = torch.cat((torch.topk(self.data['priority'][:old], self.capacity-recent).indices,
                             torch.arange(old, n)))
            self.data = subset(self.data, ids)

    def state_dict(self):
        return dict(capacity=self.capacity, data=self.data, rng=self.rng.get_state())

    def load_state_dict(self, state):
        assert state['capacity'] == self.capacity
        self.data = state['data']; self.rng.set_state(state['rng'])

    def weights(self):
        # Each stored ordinary PBS has equal row weight. Hand weights remain
        # posterior + counterfactual floor in fit_weighted.
        return torch.ones(len(self.data['last']))
