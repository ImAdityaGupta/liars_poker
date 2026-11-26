"""Read-only forecasts for the depth learners' round-boundary evaluation gate."""
import json
import math
import threading
from datetime import datetime
from statistics import median


def timestamp(value):
    try:
        return datetime.fromisoformat(value.replace('Z', '+00:00')).timestamp()
    except (AttributeError, TypeError, ValueError):
        return None


class EvaluationEvents:
    """Track phase starts incrementally; never read models or touch the learner."""
    def __init__(self, path):
        self.path = path
        self.offset = 0
        self.state = {}
        self.lock = threading.Lock()

    def read(self):
        with self.lock:
            try:
                with self.path.open('rb') as stream:
                    if self.path.stat().st_size < self.offset:
                        self.offset = 0
                        self.state = {}
                    stream.seek(self.offset)
                    while True:
                        line = stream.readline()
                        if not line or not line.endswith(b'\n'):
                            break
                        self.offset = stream.tell()
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        kind = event.get('kind')
                        if kind in ('collection_start', 'evaluation_start', 'fit_start'):
                            self.state = dict(phase=kind, started=timestamp(event.get('utc')))
                        elif kind in ('round_complete', 'evaluation_complete', 'paused', 'disk_guard', 'failed'):
                            self.state = dict(phase=kind, started=timestamp(event.get('utc')))
            except OSError:
                pass
            return dict(self.state)


def components(row):
    teacher = row.get('teacher', {})
    return [float(row.get('collection', {}).get('seconds', 0)),
            float(teacher.get('seconds', 0)),
            float(teacher.get('old_refresh', {}).get('seconds', 0)),
            float(row.get('fit', {}).get('seconds', 0))]


def evaluation_forecast(data, clock=None):
    """Mirror max(3600, 4 * last_eval_seconds), checked only after a round.

    Durations use the recent three rounds. The range is a timing guide, not a
    statistical confidence interval; each scenario respects the round boundary.
    All arithmetic uses VM-relative time. The browser supplies the wall clock.
    """
    clock = clock or {}
    status = data.get('status', {})
    active = data.get('active', {})
    progress = data.get('in_progress', {})
    now = data.get('server_time', 0)
    kind = status.get('kind', '')
    if data.get('pause_requested') or kind in ('paused', 'disk_guard', 'failed', 'smoke_complete'):
        return dict(state='unavailable', reason='Run is paused, stopping, or waiting for intervention.')
    if data.get('pairwise', {}).get('supervisor', {}).get('kind') == 'evaluating':
        return dict(state='unavailable', reason='A separate evaluation queue is running; training ETA resumes afterward.')
    for key in ('opening_diagnostic', 'all_nodes_diagnostic'):
        diagnostic = data.get(key, {})
        if diagnostic and not diagnostic.get('results', {}).get('complete') and diagnostic.get('status', {}).get('kind') != 'failed':
            return dict(state='unavailable', reason='A separate diagnostic is running; training ETA resumes afterward.')
    age = max(0, now - (timestamp(status.get('utc')) or now))
    if age > 1800:
        return dict(state='unavailable', reason='No worker event for over 30 minutes; waiting for fresh progress before estimating.')

    evaluations = [e for e in data.get('evaluations', []) if e.get('seconds', 0) > 0]
    last_eval = evaluations[-1] if evaluations else None
    eval_seconds = median([e['seconds'] for e in evaluations[-3:]]) if evaluations else None
    gate = max(3600, 4 * last_eval['seconds']) if last_eval else 0
    completed_training = float(active.get('training_seconds', 0))
    elapsed_since_eval = max(0, completed_training - (last_eval or {}).get('training_seconds', 0))
    common = dict(gate_seconds=gate, training_since_eval_seconds=elapsed_since_eval,
                  evaluation_seconds=eval_seconds, timing_rounds=min(3, len(data.get('training', []))))
    if clock.get('phase') == 'evaluation_start' and not progress:
        elapsed = max(0, now - (clock.get('started') or now))
        if eval_seconds is None:
            return dict(**common, state='evaluating', round=active.get('round'),
                        reason='First evaluation is running; its duration is not yet calibrated.')
        remaining = max(60, eval_seconds - elapsed)
        return dict(**common, state='evaluating', round=active.get('round'),
                    start_seconds=0, start_range_seconds=[0, 0],
                    point_seconds=remaining,
                    point_range_seconds=[max(60, .8 * eval_seconds - elapsed), max(remaining, 1.2 * eval_seconds - elapsed)],
                    overdue=elapsed > eval_seconds)

    history = [components(r) for r in data.get('training', [])[-3:]]
    history = [parts for parts in history if sum(parts) > 0]
    if not history or eval_seconds is None:
        return dict(**common, state='warming_up', reason='First graph point follows the first fitted round; collecting timings.')
    parts = [median(values) for values in zip(*history)]
    typical_round = sum(parts)
    ratios = [sum(values) / typical_round for values in history]
    scales = [max(.5, min(.8, min(ratios))), 1., min(2., max(1.2, max(ratios)))]
    elapsed = max(0, float(progress.get('elapsed_seconds', 0)))

    def remaining_round(scale):
        collection, queries, refresh, fit = [v * scale for v in parts]
        if kind == 'query_label_progress':
            spent = float(status.get('seconds', 0)) + age
            budget = float(status.get('budget_seconds') or math.inf)
            expected = refresh if progress.get('query_pass', 1) > 1 else queries
            # Query costs vary by public group; do not extrapolate rows/second.
            remaining = max(60, min(expected, budget) - spent)
            return remaining + fit + (0 if progress.get('query_pass', 1) > 1 else refresh)
        if kind.startswith('fit_') or kind == 'collection_saved':
            spent = max(0, now - (clock.get('started') or now)) if clock.get('phase') == 'fit_start' else 0
            return max(15, fit - spent)
        return max(60, collection - elapsed) + queries + refresh + fit

    def scenario(scale):
        training = completed_training
        wait = 0.
        round_number = int(active.get('round', 0))
        if progress:
            wait = remaining_round(scale)
            training += elapsed + wait
            round_number = int(progress.get('round', round_number + 1))
        target = (last_eval or {}).get('training_seconds', 0) + gate
        if training < target:
            rounds = math.ceil((target - training) / (typical_round * scale))
            wait += rounds * typical_round * scale
            round_number += rounds
        return wait, round_number

    scenarios = [scenario(scale) for scale in scales]
    wait, next_round = scenarios[1]
    starts = [s[0] for s in scenarios]
    finishes = [s[0] + eval_seconds * scale for s, scale in zip(scenarios, (.8, 1., 1.2))]
    return dict(**common, state='training', round=next_round,
                possible_rounds=sorted(set(s[1] for s in scenarios)),
                start_seconds=wait, start_range_seconds=[min(starts), max(starts)],
                point_seconds=wait + eval_seconds, point_range_seconds=[min(finishes), max(finishes)],
                typical_round_seconds=typical_round)
