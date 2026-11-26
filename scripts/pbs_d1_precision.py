"""Resumable hand-integrated D1 scoring with streamed opening prefixes.

The attacker still uses exact fresh-block moments and eight past-state draws.
Scoring randomness is independent. Only the visited opening rows are retained.
The one-reply control changes the estimator, never either player's choices.
"""
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs30_range_eval import action_marginal, condition_action
from scripts.pbs_match_controls import action_correction
from scripts.pbs_block_response_service import OpeningBank


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''): digest.update(chunk)
    return digest.hexdigest()


def save_state(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    torch.save(value, tmp); tmp.replace(path)


def save_bank(folder, bank, identity):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(identity=identity, updates=bank.updates, arrays={})
    for name in ('mean', 'sampled', 'belief', 'draws'):
        path = folder / (name + '.npy'); tmp = path.with_suffix('.npy.tmp')
        with tmp.open('wb') as stream: np.save(stream, getattr(bank, name).numpy())
        tmp.replace(path)
        manifest['arrays'][name] = dict(sha256=file_sha(path), bytes=path.stat().st_size)
    path = folder / 'manifest.json'; tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(manifest, indent=2)); tmp.replace(path)


def load_bank(folder, identity):
    folder = Path(folder); path = folder / 'manifest.json'
    if not path.exists(): return None
    manifest = json.loads(path.read_text())
    if manifest['identity'] != identity: raise ValueError('Opening fingerprint mismatch')
    arrays = {}
    for name, meta in manifest['arrays'].items():
        path = folder / (name + '.npy')
        if path.stat().st_size != meta['bytes'] or file_sha(path) != meta['sha256']:
            raise ValueError('Opening checksum mismatch: ' + name)
        # Private copy-on-write mapping: the scorer never modifies these arrays.
        arrays[name] = torch.from_numpy(np.load(path, mmap_mode='c'))
    return OpeningBank(**arrays, updates=manifest['updates'])


@torch.no_grad()
def reply_control(search, attacker, history, seat, joint, actual, columns):
    """Conditional per-action defender payoff under next-reply-then-CALL.

    Uses both hands and the scorer's actual joint ONLY in the scoring baseline.
    The attacker's cached behavior is a public-history function. No scoring
    state is passed into attacker construction.
    """
    actor = history.bit_count() % 2; last = history.bit_length() - 1
    truth = search.t.double(); values = []
    raises = [int(a)-1 for a in columns.tolist() if int(a) > 0]
    if actor != seat:
        attacker.population.query([history | (1 << a) for a in raises])
    for a in columns.tolist():
        if a == 0:
            payoff = truth[:, :, last] if actor != seat else 1-truth[:, :, last]
        elif actor == seat:
            payoff = truth[:, :, a-1]  # Attacker calls the defender's raise.
        else:
            probs = torch.as_tensor(attacker.population.probs[history | (1 << (a-1))],
                                    device=truth.device, dtype=torch.float64)
            if seat == 0:
                payoff = probs[:, 0, None]*(1-truth[:, :, a-1])
                payoff = payoff + torch.einsum('xb,xyb->xy', probs[:, 1:], truth)
            else:
                payoff = probs[None, :, 0]*(1-truth[:, :, a-1])
                payoff = payoff + torch.einsum('yb,xyb->xy', probs[:, 1:], truth)
        values.append(payoff)
    likelihood = actual[:, :, None] if actor == 0 else actual[:, None, :]
    conditional = joint[None] * likelihood.double()
    mass = conditional.sum((1, 2))
    return ((conditional * torch.stack(values)).sum((1, 2)) / mass.clamp_min(1e-300))[:, None]


@torch.no_grad()
def walk(search, attacker, seat, seed, controls=None, *, opening_policy=None,
         opening_belief=None, state=None, prefix_only=False, log=None):
    """Pause after three opening plies, before a possible expensive boundary query.

    The final opening decision needs only one outgoing policy/belief row, not
    the million-edge opening. A resumed trajectory has the identical RNG state.
    """
    log = log or (lambda **kw: None); started = time.perf_counter()
    device = search.d.device; h = len(search.d); k = search.t.shape[-1]
    rng = np.random.default_rng(seed)
    if state is None:
        joint = (search.d.double()/search.d.double().sum())[None]
        x = search.d.new_full((1, h), 1/h); y = x.clone()
        history = root = node = 0; root = -1; queries = 0; unsupported = []
        p, b = opening_policy, opening_belief; tail = False
        cv = np.zeros((len(controls.names) if controls else 0)+1)
    else:
        if state.get('done'): return copy.deepcopy(state)
        joint, x, y = (state[name].to(device) for name in ('joint', 'x', 'y'))
        history, root, node = (state[name] for name in ('history', 'root', 'node'))
        p, b = state['policy'], state['belief']; tail = True
        cv = np.asarray(state['controls']).copy(); queries = state['new_solves']
        unsupported = list(state['unsupported']); rng.bit_generator.state = state['rng']

    def finish(score, plies):
        return dict(done=True, score=score, controls=cv.tolist(), plies=plies,
                    new_solves=queries, unsupported=unsupported,
                    seconds=time.perf_counter()-started)

    for ply in range(history.bit_count(), k+1):
        actor = ply % 2; last = history.bit_length()-1
        if last == k-1:
            wins = search.t[:, :, -1].double() if actor != seat else 1-search.t[:, :, -1].double()
            return finish(float((joint[0]*wins).sum()), ply+1)
        tree = search.tree(root, 0); off = int(tree.offsets[node]); degree = int(tree.degrees[node])
        columns = tree.column[off:off+degree]; edges = torch.arange(off, off+degree)
        if prefix_only and ply == 3:
            return dict(done=False, history=history, root=root, node=node,
                        joint=joint.cpu(), x=x.cpu(), y=y.cpu(),
                        policy=p[edges.to(p.device)].cpu().clone(),
                        belief=b[edges.to(b.device)].cpu().clone(), rng=rng.bit_generator.state,
                        controls=cv.tolist(), new_solves=queries, unsupported=unsupported)
        if actor == seat:
            actual = (p if tail else p[edges.to(p.device)])[None].to(device)
        else:
            choices = torch.as_tensor(attacker.choices([history]), device=device)
            actual = (choices[:, None, :] == columns[None, :, None]).float()
            attacker.population.query([history])
            support = torch.as_tensor(attacker.population.reaches[history] > 0, device=device)
            marginal = joint.sum(2 if seat == 0 else 1)[0]
            unsupported.append(float(marginal[~support].sum()))
        assert torch.isfinite(actual).all() and (actual >= 0).all() and (actual.sum(1) > 0).all()
        actual = actual/actual.sum(1, keepdim=True)
        prob = action_marginal(joint, actual, actor); prob /= prob.sum(1, keepdim=True)
        chosen = min(int(np.searchsorted(prob[0].cpu().numpy().cumsum(), rng.random())), degree-1)
        choice = torch.tensor([chosen], device=device)
        if controls:
            value = controls.baselines([history], joint, actual, prob, columns[None],
                torch.ones_like(columns[None], dtype=torch.bool), torch.tensor([last], device=device),
                actor, torch.tensor([seat], device=device))
            cv[:-1] += action_correction(prob, value, choice)[0].cpu().numpy()
        value = reply_control(search, attacker, history, seat, joint[0], actual[0], columns)
        cv[-1] += float(action_correction(prob, value[None], choice)[0, 0])
        joint = condition_action(joint, actual[:, chosen].double(), actor)
        action = int(columns[chosen]); edge = off+chosen
        if action == 0:
            wins = search.t[:, :, last].double() if actor != seat else 1-search.t[:, :, last].double()
            return finish(float((joint[0]*wins).sum()), ply+1)
        belief = b[chosen if tail else edge][None].to(device)
        if actor == 0: x = valid_range(x*belief)
        else: y = valid_range(y*belief)
        tail = False; history |= 1 << (action-1); node = int(tree.child[edge])
        boundary = node < 0 or int(tree.degrees[node]) == 0
        if boundary and history.bit_length() < k:
            assert (ply+1) % 2 == 0
            root = history.bit_length()-1; node = 0
            weights = np.arange(1, attacker.population.updates+1, dtype=float)
            draw = int(np.searchsorted(np.cumsum(weights/weights.sum()), rng.random()))+1
            solved = search.solve(root, 0, x, y, attacker.population.updates,
                                  torch.tensor([draw], device=device), values=False)
            p = solved['sampled_policy'][0].cpu(); b = solved['belief_policy'][0].cpu()
            del solved; search.clear(); queries += 1
        log(kind='d1_game_action', seat=seat, ply=ply+1, latest_claim=action)
    raise RuntimeError('Trajectory did not terminate')


def choose_coefficients(records):
    """Select using leave-one-out pilot errors; final samples stay independent."""
    raw = np.array([r['score'] for r in records]); cv = np.array([r['controls'] for r in records])
    assert len(raw) >= 8 and cv.shape[1] == 2
    def fit(y, x):
        x = x-x.mean(0); y = y-y.mean()
        ridge = max(float(np.trace(x.T@x))*.005, 1e-9)
        return np.clip(-np.linalg.solve(x.T@x+ridge*np.eye(2), x.T@y), -2, 2)
    fixed = [np.zeros(2), np.array([1., 0.]), np.array([0., 1.])]
    losses = [np.var(raw+cv@c, ddof=1) for c in fixed]
    loo = []
    for i in range(len(raw)):
        keep = np.arange(len(raw)) != i; coef = fit(raw[keep], cv[keep])
        loo.append(raw[i]+cv[i]@coef - np.mean(raw[keep]+cv[keep]@coef))
    losses.append(float(np.mean(np.square(loo))))
    selected = int(np.argmin(losses)); coef = fixed[selected] if selected < 3 else fit(raw, cv)
    return dict(coefficients=coef.tolist(), selected=['raw','hybrid_unit','reply_unit','pilot_ridge'][selected],
                planning_variance=max(float(losses[selected]), 1e-6), pilot_count=len(raw), losses=list(map(float, losses)))


def sample_plan(pilots, half_width=.01, max_p1=2048, p2=1024):
    fits = [choose_coefficients(rows) for rows in pilots]
    # 50% variance cushion; sample size fixed before any confirmation scores.
    variance = [f['planning_variance']*1.5 for f in fits]
    budget = (2*half_width/1.96)**2
    p2 = max(p2, int(np.ceil(2*variance[1]/budget)))
    p1 = max(64, int(np.ceil(variance[0]/max(budget-variance[1]/p2, 1e-12))))
    return dict(fits=fits, requested=[p1,p2], planned=[min(p1,max_p1),min(p2,2048)],
                capped=p1>max_p1 or p2>2048, half_width_target=half_width,
                interval='fixed confirmation N; independent coefficient/allocation pilot; conditional on frozen attacker')


def summarize(records, plan):
    seats=[]
    for seat in (0,1):
        rows=[r for r in records if r['seat']==seat]
        if len(rows)<2:seats.append(None);continue
        c=np.array(plan['fits'][seat]['coefficients'])
        values=np.array([r['score']+np.dot(r['controls'],c) for r in rows])
        se=float(values.std(ddof=1)/np.sqrt(len(values)));mean=float(values.mean())
        seats.append(dict(n=len(rows),win_percent=100*mean,se=se,
                          ci95=[100*(mean-1.96*se),100*(mean+1.96*se)]))
    complete=all(s is not None and s['n']==n for s,n in zip(seats,plan['planned']))
    balanced=None
    if all(seats):
        mean=sum(s['win_percent'] for s in seats)/2
        half=100*1.96*.5*np.sqrt(sum(s['se']**2 for s in seats))
        balanced=dict(win_percent=mean,ci95=[mean-half,mean+half],half_width_pp=half)
    return dict(complete=complete,seats=seats,balanced=balanced,
                uncertainty='Final fixed-N 95% normal CI; interim intervals are descriptive. Attacker approximation excluded.')
