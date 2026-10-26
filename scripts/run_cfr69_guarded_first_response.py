"""Ten-hour guarded P22 first-response resolver and self-generative loop.

The resolver is restricted to a preregistered balanced public-root panel. P1
uses P22 to open, the guarded tabular CFR+ response only at panel roots, and B
elsewhere and after that response. Leaf continuation values are Monte Carlo
estimates under B, J, always-call, and frozen depth-one responders.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.benchmark_cfr69_first_response_leaves import run_prefix

RUN = Path(os.environ.get("CFR69_RUN", "artifacts/cfr69_guarded_first_response_run_20261020"))
DATA = Path("artifacts/cfr69_opening_rollout_bench_20261020")
PANEL_PATH = Path("artifacts/cfr69_first_response_bench_20261020/balanced_first_response_panels.json")
P22_PATH = Path("artifacts/cfr69_meta_20261020/iteration_21/opening_policy.npy")
B_PATH = DATA / "base_policy"
J_PATH = DATA / "j_policy"
DURATION_HOURS = 10
VALUE_REPS = 8
EVAL_REPS = 16
SOLVE_ITERS = 500
BATCH = 32768
HISTORY_BATCH = 32
EVAL_GAMES = 8192
FIRST_ONLY_FROM = int(os.environ.get("CFR69_FIRST_ONLY_FROM", "3"))
COLUMN_WORKERS = int(os.environ.get("CFR69_COLUMN_WORKERS", "4"))
SOLVER = os.environ.get("CFR69_SOLVER", "root_gadget")
LP_WORKERS = int(os.environ.get("CFR69_LP_WORKERS", "8"))
if SOLVER not in {"root_gadget", "guarded_lp"}:
    raise ValueError(f"Unsupported CFR69_SOLVER={SOLVER}")


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


class OverlayResponder(BatchedLimitedBestResponse):
    """Depth-one P2 responder to P22 plus saved P1 response rows."""
    def __init__(self, policy, opening, response_rows, **kwargs):
        self.response_rows = response_rows
        super().__init__(policy, depth=1, root_probabilities=opening, **kwargs)

    def _probs_uncached(self, hid: int) -> np.ndarray:
        saved = self.response_rows.get(int(hid))
        if saved is None:
            return super()._probs_uncached(hid)
        return saved

    def _fetch(self, hids: list[int]) -> None:
        # BatchedLimitedBestResponse._fetch evaluates network rows directly,
        # without calling _probs_uncached. Seed saved rows first so both the
        # lookahead and Bayesian reach use the actual composite P1 policy.
        for hid in hids:
            saved = self.response_rows.get(int(hid))
            if saved is not None:
                self._probs.put(int(hid), saved)
        super()._fetch(hids)


def action_list(r, k):
    return [CALL, *range(r + 1, k)]


def action_columns(actions):
    return [0 if a == CALL else a + 1 for a in actions]


def exact_call_values(truth, r, n):
    out = np.zeros((n, n), np.float32)
    out[:] = np.where(truth[r], -1.0, 1.0)
    return out


def menu_engine(name, base_path, opening, cache_path=None, responder=None):
    if responder is not None:
        engine = BatchedOpeningRollout(str(base_path), "cuda",
                                       responder_opening_policy=opening)
        engine.responder = responder
        engine.batch_responder = True
        engine.responder_history_batch_size = HISTORY_BATCH
        return engine
    if name == "R0":
        return BatchedOpeningRollout(str(base_path), "cuda", depth1_responder=True,
                                     batch_responder=True,
                                     responder_history_batch_size=HISTORY_BATCH,
                                     responder_opening_policy=opening)
    if name == "B":
        return BatchedOpeningRollout(str(base_path), "cuda")
    if name == "J":
        return BatchedOpeningRollout(str(base_path), "cuda", opponent=str(J_PATH))
    raise ValueError(name)


def responder_first_only(name):
    return name.startswith("R") and int(name[1:]) >= FIRST_ONLY_FROM


def cache_save(engine, path, source_hash, previous_keys):
    if engine.responder is None:
        return
    choices = engine.responder.later_choices if hasattr(engine.responder, "later_choices") else {}
    # The rollout wrapper holds its own cache, which is what avoids repeated BR queries.
    obj = {"source_sha256": source_hash,
           "choices": [[str(h), int(hand), int(a)] for (h, hand), a in engine.later_choices.items()
                       if (h, hand) not in previous_keys]}
    atomic_json(path, obj)


def cache_load(engine, path, source_hash):
    if engine.responder is None or not path.exists():
        return 0
    obj = json.loads(path.read_text(encoding="utf-8"))
    if obj.get("source_sha256") != source_hash:
        raise ValueError(f"Responder cache source mismatch: {path}")
    loaded = {(int(h), int(hand)): int(a) for h, hand, a in obj["choices"]}
    engine.later_choices.update(loaded)
    return len(loaded)


def collect_root(c, r, name, engine, base_br, opening, run_dir, seed_offset=0,
                 source_hash=""):
    """Return utility[action, P1 hand, P2 hand, continuation option]."""
    root_dir = run_dir / "roots" / f"c{c:02d}_r{r:02d}"
    root_dir.mkdir(parents=True, exist_ok=True)
    first_only = responder_first_only(name)
    artifact_name = f"{name}_first_only" if first_only else name
    target = root_dir / f"column_{artifact_name}.npy"
    if target.exists():
        return np.load(target, mmap_mode="r")
    k, n = base_br.k, base_br.n
    actions = action_list(r, k)
    pairs, prob = deal_distribution(base_br.spec, base_br.hands)
    supported = opening[pairs[:, 0], c] > 0
    pairs = pairs[supported]
    h0, h1 = pairs[:, 0].astype(np.uint8), pairs[:, 1].astype(np.uint8)
    values = np.zeros((len(actions), n, n), dtype=np.float32)
    truth = np.stack(base_br.truth)
    values[0] = exact_call_values(truth, r, n)
    if len(actions) > 1:
        cache_path = RUN / "responder_choice_cache" / f"{artifact_name}_{source_hash[:12]}" / f"c{c:02d}_r{r:02d}.json"
        previous_keys = set(engine.later_choices)
        loaded = cache_load(engine, cache_path, source_hash) if name.startswith("R") else 0
        start = time.monotonic()
        first_choices = None
        if first_only:
            # Every replicate sees the same first P2 infoset for a given
            # (P1 raise, P2 hand). Resolve these choices once per public root.
            table = np.full((k, n), -2, dtype=np.int64)
            hands = np.arange(n)
            for a in actions[1:]:
                hid = (1 << c) | (1 << r) | (1 << a)
                table[a] = engine.responder.depth_one_choices_many(
                    [hid] * n, hands, 1, history_batch_size=HISTORY_BATCH)
            first_choices = torch.as_tensor(table, device="cuda")
        for ai, a in enumerate(actions[1:], start=1):
            rows = len(h0)
            acc = np.zeros(rows, dtype=np.float64)
            for rep in range(VALUE_REPS):
                rng = np.random.default_rng(np.random.SeedSequence([20261020, c, r, a, rep + seed_offset]))
                uniforms = rng.random((rows, k), dtype=np.float32)
                for lo in range(0, rows, BATCH):
                    hi = min(rows, lo + BATCH)
                    result = run_prefix(engine, h0[lo:hi], h1[lo:hi], c, r,
                                        np.full(hi-lo, a, dtype=np.uint8),
                                        uniforms[lo:hi],
                                        responder_first_only=first_only,
                                        first_choices_by_claim=first_choices)
                    acc[lo:hi] += result
            values[ai, h0, h1] = (acc / VALUE_REPS).astype(np.float32)
            if (ai % 10 == 0) or ai == len(actions)-1:
                emit("leaf_progress", root=[c, r], option=name,
                     completed_actions=ai, total_actions=len(actions)-1,
                     elapsed_seconds=round(time.monotonic()-start, 2),
                     responder_choices=len(engine.later_choices), cache_loaded=loaded)
        if name.startswith("R"):
            cache_save(engine, cache_path, source_hash, previous_keys)
    tmp = target.with_suffix(".tmp.npy")
    np.save(tmp, values)
    tmp.replace(target)
    return values


def column_worker(name, iteration, worker_index, worker_count, source_hash):
    """Keep one model and responder alive while collecting disjoint roots."""
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    panel_doc = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"]))
             for x in panel_doc["panels"]["100"]["roots"]]
    opening = np.load(P22_PATH).astype(np.float32)
    base_policy, _ = load_policy(str(B_PATH))
    base_policy.device = torch.device("cuda")
    base_policy.model_p1.to(base_policy.device)
    base_policy.model_p2.to(base_policy.device)
    base_policy.eval()
    actions_by_root = {root: action_list(root[1], opening.shape[1]) for root in panel}
    rows = saved_response_rows(RUN, panel, actions_by_root, iteration)
    b_hash = hashlib.sha256((B_PATH/"metadata.json").read_bytes() +
                            (B_PATH/"blobs.npz").read_bytes()).hexdigest()
    p22_hash = hashlib.sha256(P22_PATH.read_bytes()).hexdigest()
    start_hash = hashlib.sha256((p22_hash+b_hash).encode()).hexdigest()
    actual_hash = responder_source_hash(start_hash, name, rows, first_only=True)
    if actual_hash != source_hash:
        raise ValueError(f"{name} source hash changed before column collection")
    responder = OverlayResponder(base_policy, opening, rows, cache_size=300_000)
    engine = menu_engine(name, B_PATH, opening, responder=responder)
    base_br = BatchedLimitedBestResponse(base_policy, depth=1)
    for index, (c, r) in enumerate(panel):
        if index % worker_count != worker_index:
            continue
        collect_root(c, r, name, engine, base_br, opening, RUN,
                     seed_offset=10000*iteration, source_hash=source_hash)
        emit("column_worker_root_complete", option=name, worker=worker_index,
             root=[c, r], panel_index=index)


def collect_new_column(panel, columns, name, iteration, source_hash,
                       engine, base_br, opening, started, deadline):
    """Resume saved columns and parallelize first-only continuation roots."""
    first_only = responder_first_only(name)
    if first_only and COLUMN_WORKERS > 1:
        targets = {root: RUN / "roots" / f"c{root[0]:02d}_r{root[1]:02d}" /
                   f"column_{name}_first_only.npy" for root in panel}
        if all(target.exists() for target in targets.values()):
            for root, target in targets.items():
                columns[root][name] = np.load(target, mmap_mode="r")
            return
        log_dir = RUN / "column_workers" / name
        log_dir.mkdir(parents=True, exist_ok=True)
        children = []
        try:
            for worker in range(COLUMN_WORKERS):
                log = (log_dir / f"worker_{worker}.log").open("a", encoding="utf-8")
                command = [sys.executable, "-u", str(Path(__file__).resolve()),
                           "--column-worker", name, str(iteration), str(worker),
                           str(COLUMN_WORKERS), source_hash]
                child = subprocess.Popen(command, cwd=ROOT, env=os.environ.copy(),
                                         stdout=log, stderr=subprocess.STDOUT)
                children.append((child, log))
            while True:
                completed = sum((RUN / "roots" / f"c{c:02d}_r{r:02d}" /
                                 f"column_{name}_first_only.npy").exists()
                                for c, r in panel)
                status("collecting_new_responder_column", started, deadline,
                       meta_iteration=iteration, completed_roots=completed,
                       total_roots=len(panel), new_option=name,
                       column_workers=COLUMN_WORKERS)
                failed = [(i, child.returncode) for i, (child, _) in enumerate(children)
                          if child.poll() is not None and child.returncode != 0]
                if failed:
                    raise RuntimeError(f"{name} column workers failed: {failed}; see {log_dir}")
                if all(child.poll() is not None for child, _ in children):
                    break
                time.sleep(5)
        finally:
            for child, log in children:
                if child.poll() is None:
                    child.terminate()
                child.wait()
                log.close()
        for root, target in targets.items():
            if not target.exists():
                raise RuntimeError(f"Missing {name} column at {root}")
            columns[root][name] = np.load(target, mmap_mode="r")
        return
    for index, (c, r) in enumerate(panel):
        columns[(c, r)][name] = collect_root(
            c, r, name, engine, base_br, opening, RUN,
            seed_offset=10000*iteration, source_hash=source_hash)
        if index % 5 == 0:
            status("collecting_new_responder_column", started, deadline,
                   meta_iteration=iteration, completed_roots=index+1,
                   total_roots=len(panel), new_option=name)


def solve_guarded(values, chance, blueprint, outside, iterations=SOLVE_ITERS,
                  device="cuda"):
    """CFR+ for P1 response, P2 root enter/opt-out, and P2 leaf options."""
    v = torch.as_tensor(values, dtype=torch.float32, device=device)
    ch = torch.as_tensor(chance, dtype=torch.float32, device=device)
    bp = torch.as_tensor(blueprint, dtype=torch.float32, device=device)
    out = torch.as_tensor(outside, dtype=torch.float32, device=device)
    A, H1, H2, M = values.shape
    # P1 action policy; P2's root action is [enter, outside]; leaf policy per (a,h2).
    p = bp.clone()
    g = torch.full((H2, 2), .5, dtype=torch.float32, device=device)
    q = torch.full((A, H2, M), 1.0/M, dtype=torch.float32, device=device)
    rp = torch.zeros_like(p); rg = torch.zeros_like(g); rq = torch.zeros_like(q)
    ap = torch.zeros_like(p); ag = torch.zeros_like(g); aq = torch.zeros_like(q)
    for t in range(1, iterations+1):
        # P1 counterfactual action values include P2's root enter reach and
        # continuation choice, while P1's own action reach is excluded.
        leaf = torch.einsum("ahbm,abm->ahb", v, q)
        q_p1 = torch.einsum("ahb,hb->ha", leaf, ch * g[:, 0][None, :])
        pv = (p * q_p1).sum(1, keepdim=True)
        rp = (rp + q_p1 - pv).clamp_min_(0)
        ps = rp.sum(1, keepdim=True)
        # If the regret sum is below the denominator floor, dividing by that
        # floor would produce a row whose probabilities sum to less than one.
        p = torch.where(ps > 1e-30, rp / ps.clamp_min(1e-30), bp)

        # P2 leaf regret matching; own reach at both earlier P2 nodes is omitted.
        # v is [a,h1,h2,m], p is [h1,a].
        leaf_mass = ch[None, :, :, None] * p.T[:, :, None, None]
        p2_leaf = -torch.einsum("ahbm,ahb->abm", v, leaf_mass[..., 0])
        qv = (q * p2_leaf).sum(2, keepdim=True)
        rq = (rq + p2_leaf - qv).clamp_min_(0)
        qs = rq.sum(2, keepdim=True)
        q = torch.where(qs > 1e-30, rq / qs.clamp_min(1e-30), torch.full_like(q, 1.0/M))

        # Root decision: compare entering (with P1 and leaf play) to outside.
        mass_h2 = ch.sum(dim=0).clamp_min(1e-30)
        enter_p1 = -torch.einsum("ha,hb,abm,ahbm->b", p, ch, q, v) / mass_h2
        root_cf = enter_p1[None, :].expand(2, -1).clone()
        root_cf[1] = out
        gv = (g * root_cf.T).sum(1, keepdim=True)
        rg = (rg + root_cf.T - gv).clamp_min_(0)
        gs = rg.sum(1, keepdim=True)
        g = torch.where(gs > 1e-30, rg / gs.clamp_min(1e-30), torch.full_like(g, .5))

        ap += t * p; ag += t * g; aq += t * q
    denom = iterations * (iterations + 1) / 2
    return (ap/denom).cpu().numpy(), (ag/denom).cpu().numpy(), (aq/denom).cpu().numpy()


def solve_lp_panel(panel, menu, iteration, started, deadline):
    """Keep CPU slots filled with one-root LP jobs, reusing saved columns."""
    targets = [RUN / "roots" / f"c{c:02d}_r{r:02d}" /
               f"policy_P{iteration:02d}.npy" for c, r in panel]
    if all(path.exists() for path in targets):
        return
    log_dir = RUN / "lp_workers" / f"P{iteration:02d}"
    log_dir.mkdir(parents=True, exist_ok=True)
    pending = [i for i, path in enumerate(targets) if not path.exists()]
    children = {}
    ipm_retries = set()

    def launch(index):
        alternate = index in ipm_retries
        suffix = "_ipm" if alternate else ""
        log = (log_dir / f"root_{index:03d}{suffix}.log").open("a", encoding="utf-8")
        command = [sys.executable, "-u", str(ROOT / "scripts" /
                   "solve_cfr69_guarded_lp_worker.py"),
                   str(iteration), str(index), str(len(panel)), json.dumps(menu)]
        env = os.environ.copy()
        env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""})
        if alternate:
            env["CFR69_LP_METHOD"] = "highs-ipm"
        child = subprocess.Popen(command, cwd=ROOT, env=env,
                                 stdout=log, stderr=subprocess.STDOUT)
        children[index] = (child, log)

    try:
        previous = -1
        while pending or children:
            while pending and len(children) < LP_WORKERS:
                index = pending.pop(0)
                if not targets[index].exists():
                    launch(index)
            completed = sum(path.exists() for path in targets)
            status("solving_roots_lp", started, deadline,
                   meta_iteration=iteration, completed_roots=completed,
                   total_roots=len(panel), menu=menu, lp_workers=LP_WORKERS,
                   active_lp_jobs=len(children), queued_lp_roots=len(pending))
            if completed != previous:
                emit("root_solved", meta_iteration=iteration,
                     completed_roots=completed, total_roots=len(panel), solver=SOLVER)
                previous = completed
            failed = []
            for index, (child, log) in list(children.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close()
                del children[index]
                if code != 0 and not targets[index].exists():
                    if index in ipm_retries:
                        failed.append((index, code))
                    else:
                        ipm_retries.add(index)
                        pending.insert(0, index)
                        emit("lp_root_retry_ipm", meta_iteration=iteration,
                             root_index=index, return_code=code)
            if failed:
                raise RuntimeError(f"LP roots failed: {failed}; see {log_dir}")
            if children:
                time.sleep(5)
    finally:
        for child, log in children.values():
            if child.poll() is None:
                child.terminate()
            child.wait()
            log.close()
    missing = [str(path) for path in targets if not path.exists()]
    if missing:
        raise RuntimeError(f"LP workers left {len(missing)} roots unsolved: {missing[:3]}")


def root_outside(values, chance, blueprint):
    """Menu-restricted P2 reference counterfactual value against B response."""
    # values: [action,h1,h2,menu]; P1 reference action distribution is B.
    mass = chance.sum(axis=0)
    # Joint mass includes chance, P22's opening reach, and B's response action.
    # Since P2 observes that action, minimize separately at every (a,h2).
    action_values = np.einsum("ha,ahbm,hb->abm", blueprint, values, chance,
                              optimize=True)
    return -action_values.min(axis=2).sum(axis=0) / np.maximum(mass, 1e-30)


def make_response_rows(root, actions, policy):
    c, r = root
    hid = (1 << c) | (1 << r)
    full = np.zeros((policy.shape[0], max(actions) + 2), dtype=np.float32)
    for j, action in enumerate(actions):
        col = 0 if action == CALL else action + 1
        full[:, col] = policy[:, j]
    return hid, full


def saved_response_rows(run_dir, panel, actions_by_root, iteration):
    rows = {}
    for root in panel:
        c, r = root
        policy = np.load(run_dir / "roots" / f"c{c:02d}_r{r:02d}"
                         / f"policy_P{iteration:02d}.npy")
        hid, full = make_response_rows(root, actions_by_root[root], policy)
        rows[hid] = full
    return rows


def responder_source_hash(start_hash, name, response_rows, first_only=False):
    digest = hashlib.sha256()
    for hid, row in sorted(response_rows.items()):
        digest.update(str(hid).encode())
        digest.update(row.tobytes())
    mode = "first_only" if first_only else "full"
    return hashlib.sha256((start_hash + name + mode + digest.hexdigest()).encode()).hexdigest()


def fresh_responder_score(policy, spec, opening, response_rows, base_policy,
                          p1_third_overlay=None):
    # Full-game one-sided depth-one responder to the current composite P1 policy.
    all_rows = dict(response_rows)
    if p1_third_overlay is not None:
        all_rows.update(p1_third_overlay.as_responder_rows())
    br = OverlayResponder(base_policy, opening, all_rows, cache_size=300_000)
    # Reconstruct ordered chance matrix from the game spec.
    deal = np.asarray([[adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
                        for h1 in br.hands] for h0 in br.hands], dtype=np.float64)
    deal /= deal.sum()
    # Warm and audit every opening root; the actual rollout below still lets
    # the responder replan at every P2 decision in the complete game.
    opening_choices=np.full((br.k,br.n),-2,dtype=np.int16)
    for c in range(br.k):
        mass = deal * opening[:, c, None]
        if mass.sum() == 0: continue
        opening_choices[c]=br.depth_one_choices_many(
            [1 << c] * br.n, np.arange(br.n), 1,
            history_batch_size=HISTORY_BATCH)
        if c % 10 == 0:
            emit("responder_progress", completed_openings=c+1, total_openings=br.k,
                 network_rows=br.network_rows)
    engine=BatchedOpeningRollout(str(B_PATH),"cuda")
    engine.responder=br
    engine.p1_third_overlay=p1_third_overlay
    engine.batch_responder=True
    engine.responder_history_batch_size=HISTORY_BATCH
    engine.root_choices=opening_choices
    pairs,pair_probability=deal_distribution(spec,br.hands)
    rep_scores=[];started=time.monotonic()
    for rep in range(EVAL_REPS):
        rng=np.random.default_rng(np.random.SeedSequence([20261020,991,rep]))
        selected_pairs=rng.choice(len(pairs),size=EVAL_GAMES,p=pair_probability)
        sampled_pairs=pairs[selected_pairs]
        h0=sampled_pairs[:,0].astype(np.uint8);h1=sampled_pairs[:,1].astype(np.uint8)
        opening_draw=rng.random(EVAL_GAMES)
        selected=(np.cumsum(opening[h0],axis=1)<=opening_draw[:,None]).sum(axis=1)
        selected=np.minimum(selected,br.k-1)
        uniforms=rng.random((EVAL_GAMES,br.k),dtype=np.float32)
        returns=np.empty(EVAL_GAMES,dtype=np.float32)
        emit("evaluation_replicate_started",replicate=rep+1,total_replicates=EVAL_REPS,
             games=EVAL_GAMES)
        for lo in range(0,EVAL_GAMES,2048):
            hi=min(EVAL_GAMES,lo+2048)
            returns[lo:hi]=engine.run(h0[lo:hi],h1[lo:hi],selected[lo:hi].astype(np.uint8),
                                       uniforms[lo:hi],p1_response_rows=response_rows)
        rep_scores.append(float(returns.mean()))
        emit("evaluation_replicate",replicate=rep+1,total_replicates=EVAL_REPS,
             games=EVAL_GAMES,p1_expected_payoff=rep_scores[-1],
             seconds=round(time.monotonic()-started,2))
    mean=float(np.mean(rep_scores));p2_win=(1.0-mean)/2.0
    se=float(np.std(rep_scores,ddof=1)/np.sqrt(EVAL_REPS)/2.0) if EVAL_REPS>1 else float("nan")
    margin=1.96*se
    return {"replicates":EVAL_REPS,"p1_expected_payoff":mean,
            "p2_win_probability":p2_win,
            "d1_discovered_exploitability":float(p2_win-.5),
            "p2_win_ci95":[float(p2_win-margin),float(p2_win+margin)],
            "d1_exploitability_ci95":[float(p2_win-.5-margin),float(p2_win-.5+margin)],
            "replicate_p1_payoffs":rep_scores,
            "games_per_replicate":EVAL_GAMES,
            "seconds":round(time.monotonic()-started,2),
            "responder_network_rows":int(br.network_rows),
            "responder_network_queries":int(br.network_queries),
            "rollout_cache_choices":len(engine.later_choices)}, br


def emit(event, **fields):
    row = {"utc": utc(), "event": event, **fields}
    with (RUN / "progress.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row)+"\n"); f.flush(); os.fsync(f.fileno())
    print(json.dumps(row), flush=True)


def status(stage, started, deadline, **fields):
    atomic_json(RUN / "status.json", {"updated_utc": utc(), "stage": stage,
                                      "started_utc": started.isoformat(),
                                      "deadline_utc": deadline.isoformat() if deadline else None,
                                      **fields})


def main():
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    started = datetime.now(timezone.utc)
    unbounded = os.environ.get("CFR69_FOREVER") == "1"
    deadline = (None if unbounded else
                datetime.fromisoformat(os.environ["CFR69_DEADLINE_UTC"])
                if "CFR69_DEADLINE_UTC" in os.environ else
                started + timedelta(hours=DURATION_HOURS))
    resume = os.environ.get("CFR69_RESUME") == "1"
    RUN.mkdir(parents=True, exist_ok=True)
    panel_doc = json.loads(PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    opening = np.load(P22_PATH).astype(np.float32)
    base_policy, spec = load_policy(str(B_PATH))
    base_policy.device = torch.device("cuda")
    base_policy.model_p1.to(base_policy.device)
    base_policy.model_p2.to(base_policy.device)
    base_policy.eval()
    base_br = BatchedLimitedBestResponse(base_policy, depth=1)
    actions_by_root = {root: action_list(root[1], base_br.k) for root in panel}
    b_hash = hashlib.sha256((B_PATH/"metadata.json").read_bytes() + (B_PATH/"blobs.npz").read_bytes()).hexdigest()
    p22_hash = hashlib.sha256(P22_PATH.read_bytes()).hexdigest()
    j_hash = hashlib.sha256((J_PATH/"metadata.json").read_bytes() + (J_PATH/"blobs.npz").read_bytes()).hexdigest()
    start_hash = hashlib.sha256((p22_hash+b_hash).encode()).hexdigest()
    manifest = {"instance_id":"55757575", "gpu":"RTX 5090",
                "duration_hours":(deadline-started).total_seconds()/3600 if deadline else None,
                "started_utc":started.isoformat(),
                "deadline_utc":deadline.isoformat() if deadline else None,
                "run_mode":"unbounded" if unbounded else "deadline",
                "resumed":resume,
                "policy":"P22 opening; guarded resolver at balanced 100-root panel; B elsewhere and later",
                "guard":("per-P2-hand B-reference LP constraint" if SOLVER == "guarded_lp"
                         else "P2 root enter/opt-out CFR+ gadget, menu-restricted B-reference counterfactual value"),
                "solver":SOLVER,
                "lp_workers":LP_WORKERS if SOLVER == "guarded_lp" else None,
                "menu_initial":["B","J","always_call","R0(P22+B D1)"] ,
                "replicates_per_leaf_option":VALUE_REPS,
                "evaluation_replicates":EVAL_REPS,
                "cfr_plus_iterations_per_root":SOLVE_ITERS if SOLVER == "root_gadget" else None,
                "paired_games_per_responder_replicate":EVAL_GAMES,
                "guard_fallback_threshold":None,
                "responder_continuation_schedule":
                    f"full depth-one R0-R{FIRST_ONLY_FROM-1}; "
                    f"first P2 suffix decision only for R{FIRST_ONLY_FROM}+",
                "first_only_from_responder":FIRST_ONLY_FROM,
                "panel_roots":len(panel), "panel_coverage":panel_doc["panels"]["100"]["game_mass"],
                "panel_leaf_row_fraction":panel_doc["panels"]["100"]["fraction_of_full_leaf_rows"],
                "P22_sha256":p22_hash,"B_sha256":b_hash,"J_sha256":j_hash,
                "run_root":str(RUN)}
    atomic_json(RUN/"manifest.json", manifest)
    emit("run_started", **manifest)
    status("loading", started, deadline)
    try:
        fixed_names = ("B", "J", "R0")
        fixed_complete = all(
            (RUN / "roots" / f"c{c:02d}_r{r:02d}" / f"column_{name}.npy").exists()
            for c, r in panel for name in fixed_names)
        if resume and (RUN / "baseline.json").exists() and fixed_complete:
            baseline_score = json.loads((RUN / "baseline.json").read_text(encoding="utf-8"))
            r0_responder = None
            emit("baseline_reused", score=baseline_score)
        else:
            baseline_score, r0_responder = fresh_responder_score(
                None, spec, opening, {}, base_policy)
            atomic_json(RUN/"baseline.json", baseline_score)
            emit("baseline_score", score=baseline_score)
        # Reused frozen menu columns are collected once, then only new R_i columns
        # are needed in later meta iterations.
        columns = {root:{} for root in panel}
        # Existing columns need no live rollout engines during resume.
        engines = ({"B": menu_engine("B", B_PATH, opening),
                    "J": menu_engine("J", B_PATH, opening),
                    "R0": menu_engine("R0", B_PATH, opening,
                                      responder=r0_responder)}
                   if not fixed_complete else {})
        menu_names = ["B","J","Call","R0"]
        meta = 0
        if resume:
            for root in panel:
                c, r = root
                for name in ("B", "J", "R0"):
                    columns[root][name] = collect_root(
                        c, r, name, engines.get(name), base_br, opening, RUN,
                        source_hash=start_hash if name == "R0" else
                        b_hash if name == "B" else j_hash)
            completed = sorted(RUN.glob("iteration_*/summary.json"))
            for path in completed:
                saved = json.loads(path.read_text(encoding="utf-8"))
                iteration = int(saved["meta_iteration"])
                if iteration != meta + 1:
                    raise ValueError(f"Missing completed iteration before {path}")
                response_rows = saved_response_rows(RUN, panel, actions_by_root, iteration)
                name = f"R{iteration}"
                menu_names.append(name)
                # Completed clean-run summaries already contain the corrected
                # full-game fresh responder score. Recomputing it on every
                # restart is expensive and retains large lookahead caches.
                if responder_first_only(name):
                    fresh = None
                    engine = None
                    emit("iteration_reused", meta_iteration=iteration,
                         responder=saved["responder"])
                else:
                    score, fresh = fresh_responder_score(
                        None, spec, opening, response_rows, base_policy)
                    saved.setdefault("original_responder_score", saved["responder"])
                    saved["responder"] = score
                    saved["evaluation_rescored_utc"] = utc()
                    atomic_json(path, saved)
                    engine = menu_engine(name, B_PATH, opening, responder=fresh)
                    emit("iteration_rescored", meta_iteration=iteration,
                         responder=score)
                source_hash = responder_source_hash(
                    start_hash, name, response_rows,
                    first_only=responder_first_only(name))
                collect_new_column(panel, columns, name, iteration, source_hash,
                                   engine, base_br, opening, started, deadline)
                del engine, fresh
                gc.collect()
                meta = iteration
        while deadline is None or datetime.now(timezone.utc) < deadline:
            status("collecting_values", started, deadline, meta_iteration=meta,
                   completed_roots=0, total_roots=len(panel), menu=menu_names)
            expired = False
            for index, root in enumerate(panel):
                c,r = root
                for name in ("B","J","R0"):
                    if name not in columns[root]:
                        columns[root][name] = collect_root(c,r,name,engines[name],base_br,
                                                           opening,RUN,
                                                           source_hash=start_hash if name=="R0" else b_hash if name=="B" else j_hash)
                if index % 5 == 0:
                    status("collecting_values", started, deadline, meta_iteration=meta,
                           completed_roots=index+1,total_roots=len(panel),menu=menu_names)
                if deadline is not None and datetime.now(timezone.utc) >= deadline:
                    expired = True
                    break
            if expired:
                break
            # All fixed columns are saved, so their model/responder caches are
            # no longer needed in the growing meta-iteration loop.
            if engines:
                engines.clear()
                r0_responder = None
                gc.collect()
            if SOLVER == "guarded_lp":
                solve_lp_panel(panel, menu_names, meta+1, started, deadline)
            response_rows = {}
            summaries = []
            for ix, root in enumerate(panel):
                c,r = root; actions=actions_by_root[root]; n=base_br.n
                if SOLVER == "root_gadget":
                    ch=np.asarray([[adjustment_factor(spec,(),h0)*adjustment_factor(spec,h0,h1)
                                    for h1 in base_br.hands] for h0 in base_br.hands],dtype=np.float64)
                    ch *= opening[:,c,None]
                    vcols=[]
                    for name in menu_names:
                        if name=="Call":
                            call_col=np.empty((len(actions),n,n),dtype=np.float32)
                            truth=np.stack(base_br.truth)
                            call_col[0]=np.where(truth[r],-1.0,1.0)
                            for ai,a in enumerate(actions[1:],start=1):
                                # P2 calls P1's claim: P1 wins when that claim is true.
                                call_col[ai]=np.where(truth[a],1.0,-1.0)
                            vcols.append(call_col)
                        else:
                            vcols.append(np.asarray(columns[root][name]))
                    v=np.stack(vcols,axis=-1)
                # Action order consistency with collector.
                b_probs=base_br._probs((1<<c)|(1<<r))[:,action_columns(actions)]
                b_probs=np.asarray(b_probs,dtype=np.float32)
                b_probs/=np.maximum(b_probs.sum(1,keepdims=True),1e-30)
                # Outside value: P2's counterfactual value against B at this root.
                if SOLVER == "guarded_lp":
                    pol = np.load(RUN/"roots"/f"c{c:02d}_r{r:02d}"/
                                  f"policy_P{meta+1:02d}.npy")
                    mean_enter = None
                    min_enter = None
                    low_entry_hands = None
                    mean_entry_support = None
                else:
                    outside=root_outside(v,ch,b_probs)
                    pol,g,q=solve_guarded(v,ch,b_probs,outside)
                    # Low gadget entry can mean P2 dislikes the changed response.
                    entry_support=(ch*g[:,0][None,:]).sum(axis=1)/np.maximum(ch.sum(axis=1),1e-30)
                    mean_enter=float(g[:,0].mean())
                    min_enter=float(g[:,0].min())
                    low_entry_hands=int(np.count_nonzero(entry_support<0.05))
                    mean_entry_support=float(entry_support.mean())
                hid,full=make_response_rows(root,actions,pol)
                response_rows[hid]=full
                if SOLVER == "root_gadget":
                    np.save(RUN/"roots"/f"c{c:02d}_r{r:02d}"/f"policy_P{meta+1:02d}.npy",pol)
                summaries.append({"root":[c,r],"mean_enter_probability":mean_enter,
                                  "min_enter_probability":min_enter,
                                  "fallback_hands":0,
                                  "low_entry_support_hands":low_entry_hands,
                                  "mean_hand_entry_support":mean_entry_support,
                                  "p1_tv_from_B":float(.5*np.mean(np.abs(pol-b_probs).sum(1)))})
                if ix%10==0:
                    emit("root_solved",meta_iteration=meta+1,completed_roots=ix+1,
                         total_roots=len(panel),root=[c,r],tv=summaries[-1]["p1_tv_from_B"])
                if deadline is not None and datetime.now(timezone.utc) >= deadline:
                    expired = True
                    break
            if expired:
                break
            status("building_fresh_responder",started,deadline,meta_iteration=meta+1,
                   completed_roots=len(panel),total_roots=len(panel),menu=menu_names)
            score, fresh= fresh_responder_score(None,spec,opening,response_rows,base_policy)
            atomic_json(RUN/f"iteration_{meta+1:02d}"/"summary.json",
                        {"meta_iteration":meta+1,"menu":menu_names,"guarded":True,
                         "solver":SOLVER,
                         "responder":score,"roots":summaries,"utc":utc()})
            emit("iteration_complete",meta_iteration=meta+1,policy=meta+1,
                 responder=score,root_summary={"mean_tv":float(np.mean([x["p1_tv_from_B"] for x in summaries])),
                                               "mean_enter":(float(np.mean([x["mean_enter_probability"] for x in summaries]))
                                                             if SOLVER == "root_gadget" else None),
                                               "solver":SOLVER})
            if deadline is not None and datetime.now(timezone.utc) >= deadline:
                break
            # Freeze this responder as the next menu option; retain its policy
            # override and choice caches for continuation rollouts.
            name=f"R{meta+1}"
            if name not in menu_names:
                menu_names.append(name)
                engine=menu_engine(name,B_PATH,opening,responder=fresh)
                option_source_hash=responder_source_hash(
                    start_hash, name, response_rows,
                    first_only=responder_first_only(name))
                # The sampled option's policy is exact D1 against this P1 overlay.
                # A new continuation column is acquired before the next solve.
                collect_new_column(panel, columns, name, meta+1, option_source_hash,
                                   engine, base_br, opening, started, deadline)
                del engine
            del fresh
            gc.collect()
            meta += 1
        if deadline is not None:
            status("deadline_reached",started,deadline,last_completed_meta_iteration=meta)
            emit("deadline_reached",last_completed_meta_iteration=meta)
    except BaseException as exc:
        emit("run_error",error=repr(exc),traceback=traceback.format_exc())
        status("error",started,deadline,error=repr(exc))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--column-worker", nargs=5,
                        metavar=("NAME", "ITERATION", "INDEX", "COUNT", "SOURCE_HASH"))
    args = parser.parse_args()
    if args.column_worker:
        name, iteration, index, count, source_hash = args.column_worker
        column_worker(name, int(iteration), int(index), int(count), source_hash)
    else:
        main()
