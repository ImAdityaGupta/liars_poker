"""Root budgets for the bounded hybrid recipe screen (no game-rule changes)."""


def ratio_roots(target, ratio, edges, records, capacity):
    if target <= 0 or ratio <= 0:
        raise ValueError('Positive target and ratio required')
    second = target / (ratio * max(.01, edges[0]) + max(.01, edges[1]))
    raw = (ratio * second, second)
    # Preserve the requested ratio when either seat hits a safety bound.
    bounds = [min(16_777_216, .75*capacity/max(.01, r)) for r in records]
    scale = min(1., *(limit/n for limit, n in zip(bounds, raw)))
    return tuple(max(1024, round(n*scale)) for n in raw)
