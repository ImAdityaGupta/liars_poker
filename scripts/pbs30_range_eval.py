"""Public-trajectory evaluation with exact integration over private hands.

The evaluator's joint deal posterior is NOT the resolver's internal PBS.
The defender's fresh private iterate draws remain hidden from D1. Conditioning
scoring on those draws is legal; supplying them to the attacker is not.
Independent public trajectories, not hand pairs, are the sampling units.
"""
import math
import time
import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_batched_eval import PackedTrees
from scripts.pbs30_evaluation import Population, D1, FrozenOpponent, EvaluationBudget


def fractional_summary(scores):
    a = np.asarray(scores, dtype=np.float64)
    n = len(a)
    if not n:
        return None
    mean = float(a.mean())
    var = float(a.var(ddof=1)) if n > 1 else None
    se = math.sqrt(var/n) if var is not None else None
    return dict(games=n, trajectories=n, win_percent=100*mean,
                ci95=None if se is None else [100*max(0, mean-1.96*se), 100*min(1, mean+1.96*se)],
                variance=var, standard_error=se,
                integrated_terminal_variance=float(np.mean(a*(1-a))),
                ci_method='independent-trajectory normal interval; fractional scores')


def action_marginal(joint, policy, actor):
    """joint [N,H0,H1], policy [N,A,H_actor], returns [N,A]."""
    hands = joint.sum(2 if actor == 0 else 1)
    return (policy.double()*hands[:, None]).sum(2)


def condition_action(joint, likelihood, actor):
    weighted = joint * (likelihood[:, :, None] if actor == 0 else likelihood[:, None, :])
    mass = weighted.sum((1, 2))
    if not bool(torch.isfinite(mass).all()) or bool((mass <= 0).any()):
        raise ValueError('Sampled action has zero or invalid actual joint probability')
    return weighted / mass[:, None, None]


@torch.no_grad()
def evaluate_ranges(search, updates, particles, trajectories, seconds, log,
                    seed=90031, batch=256, opponent='d1', seats=(0, 1),
                    return_scores=False, paired_terminal=False, attackers=None, fixed_opponent=None,
                    controls=False, control_coefficients=None, stream_seed=None):
    started = time.perf_counter()
    device = search.d.device
    h, k = len(search.d), search.t.shape[-1]
    generator = torch.Generator(device=device).manual_seed(seed+70000001)
    # Independent diagnostic RNG: does not perturb action or private-seed draws.
    terminal_rng = np.random.default_rng(seed+91000001)
    deal = search.d.double()/search.d.double().sum()
    truth = search.t.double()
    root = search.d.new_full((1, h), 1/h)
    packed = PackedTrees(search)
    opening = search.solve(-1, 0, root, root, updates, values=False, trace=True)['trace']
    weights = torch.arange(1, updates+1, device=device, dtype=torch.float32)
    fixed = fixed_opponent if fixed_opponent is not None else (FrozenOpponent(opponent[5:], device) if opponent.startswith('path:') else None)
    summaries, raw = [None, None], [[], []]
    raw_controls=[[],[]]
    seat_seconds = [None, None]
    counters = []
    for defender in seats:
        if stream_seed is not None:
            stream=torch.Generator(device=device).manual_seed(stream_seed+defender*1000003)
            uniforms=torch.rand((trajectories,k+1,2),generator=stream,device=device,dtype=torch.float64)
        def sample(p,ids,ply,channel):
            if stream_seed is None:return torch.multinomial(p,1,generator=generator).flatten()
            cdf=(p.double()/p.double().sum(-1,keepdim=True)).cumsum(-1)
            if cdf.ndim==1:cdf=cdf.expand(len(ids),-1)
            return (uniforms[ids,ply,channel,None]>=cdf).sum(-1).clamp_max(cdf.shape[-1]-1)
        seat_start = time.perf_counter()
        deadline = seat_start+seconds/len(seats)
        if attackers is not None and opponent == 'd1':
            attacker = attackers[defender]
            pop = attacker.population
            pop.deadline = deadline
        else:
            pop = Population(search, defender, updates, particles, seed+1709+defender, deadline, log)
            attacker = D1(pop)
        binary = []
        def check():
            if time.perf_counter() > deadline:
                raise EvaluationBudget('Range evaluation wall-time budget')
        try:
            for begin in range(0, trajectories, batch):
                check()
                n = min(batch, trajectories-begin)
                joint = deal.expand(n, -1, -1).clone()
                histories = np.zeros(n, dtype=object if k>63 else np.int64)
                nodes = np.zeros(n,dtype=np.int64)
                roots = np.full(n, -1, dtype=np.int64)
                xx, yy = root.expand(n, -1).clone(), root.expand(n, -1).clone()
                if controls:
                    ax,ay=xx.clone(),yy.clone();cv=torch.zeros((n,2),device=device,dtype=torch.float64)
                alive = np.arange(n)
                result = torch.full((n,), float('nan'), device=device, dtype=torch.float64)
                draws = torch.multinomial(weights, n, replacement=True, generator=generator) if stream_seed is None else sample(weights,torch.arange(begin,begin+n,device=device),0,1)
                policy = opening[draws].clone()
                for ply in range(k+1):
                    if not len(alive):
                        break
                    check()
                    actor = ply % 2
                    ids = torch.as_tensor(alive, device=device)
                    edges, columns, children, degree = packed.at(roots[alive], nodes[alive], k)
                    edge_tensor = torch.as_tensor(edges, device=device)
                    cols_tensor = torch.as_tensor(columns, device=device)
                    legal = torch.arange(k+1, device=device)[None] < torch.as_tensor(degree, device=device)[:, None]
                    if actor == defender:
                        actual = policy[ids[:, None], edge_tensor]
                    elif opponent == 'd1':
                        # D1 sees only public history, never this trajectory's
                        # private draws, actual hand posterior, or internal PBS.
                        choices = torch.as_tensor(attacker.choices(histories[alive].tolist()), device=device)
                        actual = (choices[:, None, :] == cols_tensor[:, :, None]).float()
                    elif fixed:
                        ps = torch.as_tensor(np.stack(fixed.probabilities(histories[alive].tolist(), actor)), device=device)
                        actual = ps.transpose(1, 2).gather(1, cols_tensor[:, :, None].expand(-1, -1, h))
                    elif opponent in ('call', 'uniform'):
                        actual = torch.ones((len(alive), k+1, h), device=device)
                        if opponent == 'call':
                            actual[:, 1:] = 0
                    else:
                        raise ValueError(opponent)
                    actual = actual*legal[:, :, None]
                    denom = actual.sum(1, keepdim=True)
                    if bool((denom <= 0).any()) or not bool(torch.isfinite(actual).all()) or bool((actual < 0).any()):
                        raise ValueError('Invalid actual behavioral policy')
                    actual = actual/denom
                    probabilities = action_marginal(joint[ids], actual, actor)
                    chosen_gpu = sample(probabilities,ids+begin,ply,0)
                    if controls:
                        from scripts.pbs_match_controls import action_baselines,action_correction
                        lasts=torch.as_tensor([int(v).bit_length()-1 for v in histories[alive]],device=device)
                        baselines=action_baselines(search,joint[ids],actual,probabilities,cols_tensor,legal,lasts,ax[ids],ay[ids],actor,defender)
                        cv[ids]+=action_correction(probabilities,baselines,chosen_gpu)
                    selected_actual = actual[torch.arange(len(alive), device=device), chosen_gpu].double()
                    # Include CALL's likelihood before scoring the claim.
                    posterior = condition_action(joint[ids], selected_actual, actor)
                    joint[ids] = posterior
                    chosen = chosen_gpu.cpu().numpy()
                    cols = columns[np.arange(len(alive)), chosen]
                    calls = cols == 0
                    if calls.any():
                        done = alive[calls]
                        last = np.array([int(v).bit_length()-1 for v in histories[done]])
                        if (last < 0).any():
                            raise RuntimeError('CALL at opening')
                        indices = torch.as_tensor(done, device=device)
                        holds = truth[:, :, torch.as_tensor(last, device=device)].permute(2, 0, 1)
                        win = holds if actor != defender else 1-holds
                        result[indices] = (joint[indices]*win).sum((1, 2))
                    raising = ~calls
                    next_alive = alive[raising]
                    if not len(next_alive):
                        alive = next_alive
                        continue
                    selected = edges[np.arange(len(alive)), chosen][raising]
                    target = torch.as_tensor(next_alive, device=device)
                    edge = torch.as_tensor(selected, device=device)
                    # Preserve existing resolver convention, including its
                    # internal model of opponent actions. Never use joint here.
                    if actor == 0:
                        xx[target] = valid_range(xx[target]*policy[target, edge])
                    else:
                        yy[target] = valid_range(yy[target]*policy[target, edge])
                    if controls:
                        likelihood=selected_actual[torch.as_tensor(raising,device=device)].float()
                        if actor==0:ax[target]=valid_range(ax[target]*likelihood)
                        else:ay[target]=valid_range(ay[target]*likelihood)
                    nodes[next_alive] = children[np.arange(len(alive)), chosen][raising]
                    if k>63:
                        histories[next_alive] = [int(h)|(1<<(int(c)-1)) for h,c in zip(histories[next_alive],cols[raising])]
                    else:
                        histories[next_alive] |= np.left_shift(np.int64(1), cols[raising]-1)
                    if ply % 2 == 1:
                        lasts = np.array([int(v).bit_length()-1 for v in histories[next_alive]])
                        for last in np.unique(lasts):
                            check()
                            group = next_alive[lasts == last]
                            g = torch.as_tensor(group, device=device)
                            draws = torch.multinomial(weights, len(group), replacement=True, generator=generator)+1 if stream_seed is None else sample(weights,g+begin,ply+1,1)+1
                            new = search.solve(int(last), 0, xx[g], yy[g], updates, draws, values=False)['sampled_policy']
                            policy[g, :new.shape[1]] = new
                            roots[group], nodes[group] = last, 0
                    alive = next_alive
                scores = result.cpu().numpy()
                if not np.isfinite(scores).all() or scores.min() < -1e-10 or scores.max() > 1+1e-10:
                    raise RuntimeError('Invalid or unterminated range trajectory')
                raw[defender].extend(scores.tolist())
                if controls:raw_controls[defender].extend(cv.cpu().tolist())
                if paired_terminal:
                    binary.extend((terminal_rng.random(n) < scores).astype(float).tolist())
                summary = fractional_summary(raw[defender])
                log(kind='range_evaluation_progress', defender=defender, **summary,
                    target_games=trajectories, seconds=time.perf_counter()-started,
                    queried_histories=len(getattr(pop, 'moments', pop.probs)), requested_particles=pop.requested_particles,
                    skipped_particles=pop.skipped_particles, batch=batch, opponent=opponent)
        except EvaluationBudget as error:
            log(kind='range_evaluation_budget', defender=defender, reason=str(error),
                completed_trajectories=len(raw[defender]))
        summaries[defender] = fractional_summary(raw[defender])
        if controls and control_coefficients is not None and raw[defender]:
            from scripts.pbs_match_controls import summarize_controlled
            summaries[defender]=summarize_controlled(raw[defender],raw_controls[defender],control_coefficients[defender])
        if binary and summaries[defender]:
            summaries[defender]['paired_binary_diagnostic'] = fractional_summary(binary)
        seat_seconds[defender] = time.perf_counter()-seat_start
        counters.append(dict(defender=defender, queried_histories=len(getattr(pop, 'moments', pop.probs)),
                             requested_particles=pop.requested_particles, skipped_particles=pop.skipped_particles))
    gap, ci = None, None
    if all(summaries):
        gap = 100-sum(s['win_percent'] for s in summaries)
        if all(s['standard_error'] is not None for s in summaries):
            radius = 196*math.sqrt(sum(s['standard_error']**2 for s in summaries))
            ci = [gap-radius, gap+radius]
    result = dict(seats=summaries, gap_percent=gap, gap_ci95=ci, updates=updates,
                  particles=particles, batch=batch, opponent=opponent, seed=seed,
                  seconds=time.perf_counter()-started, seat_seconds=seat_seconds, counters=counters,
                  complete=all(summaries[s] and summaries[s]['games']==trajectories for s in seats),
                  metric='exact hand integration; fresh private defender draws; approximate attacker; NOT exact exploitability')
    if return_scores:
        result['scores'] = raw
        if controls:result['controls']=raw_controls
    return result
