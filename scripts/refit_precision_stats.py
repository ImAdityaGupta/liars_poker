"""Statistics and dashboard overlay for a preselected exact-opening estimator."""
import copy
import math
import statistics


METHOD = 'exact_opening_call_residual'


def estimate(info, integrated_baseline, residuals, total_games):
    q = info['tail_mass']
    if q and len(residuals) < 2:
        return None  # Never invent a zero-width interval from no tail observations.
    mean = info['win_contribution'] + integrated_baseline
    variance = 0.
    if q:
        mean += q * statistics.mean(residuals)
        variance = q*q*statistics.variance(residuals)/len(residuals)
    half = 1.96*math.sqrt(variance)
    return dict(n=total_games, tail_n=len(residuals), win_percent=100*mean,
                ci95=[100*(mean-half), 100*(mean+half)], half_pp=100*half,
                method=METHOD, tail_mass=q)


def combine(scores):
    if not all(scores.get(s) for s in ('P1', 'P2')):
        return dict(gap=None, gap_ci=None)
    gap = 100-scores['P1']['win_percent']-scores['P2']['win_percent']
    half = math.hypot(*[(scores[s]['ci95'][1]-scores[s]['ci95'][0])/2 for s in ('P1','P2')])
    return dict(gap=gap, gap_ci=[gap-half,gap+half])


def overlay(panel, precision):
    """Fixed method choice, independent of observed refit variance or win rate."""
    if panel.get('prefix') != 0 or not precision or not all(precision.get('scores',{}).values()):
        return panel
    if precision.get('opening_updates') != panel.get('opening_updates'):
        return panel
    if any(precision['scores'][s]['n'] > (panel['scores'].get(s) or {}).get('n',0) for s in ('P1','P2')):
        return panel
    result=copy.deepcopy(panel)
    result['standard_scores']=result['scores']
    result['standard_gap']=result.get('gap')
    result['standard_gap_ci']=result.get('gap_ci')
    result.update(scores=precision['scores'],gap=precision['gap'],gap_ci=precision['gap_ci'],
                  estimator=METHOD,precision_utc=precision['utc'])
    return result
