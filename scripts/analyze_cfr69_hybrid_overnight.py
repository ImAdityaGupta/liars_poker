"""Frozen hybrid behavior audit on the GPU; never changes training or policies."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_neural_suffix_policy import SuffixPolicy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.evaluate_cfr69_neural_suffix import play


def summary(x):
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=0)
    half = 1.96 * x.std(axis=0, ddof=1) / np.sqrt(len(x))
    return dict(mean=mean.tolist(), ci95=[(mean-half).tolist(), (mean+half).tolist()])


@torch.inference_mode()
def behavior(p1, p2, pairs, draws, compare=None):
    e = p1.engine
    n = len(pairs)
    hands = torch.as_tensor(pairs.astype(np.int64), device='cuda')
    hist = torch.zeros((n, 69), device='cuda')
    last = torch.full((n,), -1, device='cuda', dtype=torch.long)
    ids = torch.arange(n, device='cuda')
    mass = torch.ones(n, device='cuda')
    score = torch.zeros(n, device='cuda')
    terminal = torch.zeros((n, 70), device='cuda')
    reach = torch.zeros((n, 70), device='cuda')
    actions = torch.zeros((70, 70), device='cuda')
    contexts = torch.zeros((4, 2, 70), device='cuda')
    tv = torch.zeros(4, device='cuda')
    draws = torch.as_tensor(draws, device='cuda')
    for depth in range(70):
        if not len(ids):
            break
        actor = depth % 2
        p = (p1 if actor == 0 else p2).probs(hist, last, hands[:, actor], depth)
        assert torch.allclose(p.sum(1), torch.ones(len(ids), device='cuda'), atol=3e-6)
        reach[ids, depth] = mass
        actions[depth] = (mass[:, None] * p).sum(0)
        if compare is not None and depth < 4:
            q = compare.probs(hist, last, hands[:, actor], depth)
            contexts[depth, 0] = actions[depth]
            contexts[depth, 1] = (mass[:, None] * q).sum(0)
            tv[depth] = (mass * (p-q).abs().sum(1)/2).sum()
        call = p[:, 0]
        if depth:
            truth = e.truth[last, hands[:, 0], hands[:, 1]]
            p1win = truth.float() if actor == 1 else (~truth).float()
            score[ids] += mass * call * p1win
            terminal[ids, depth] = mass * call
        mass = mass * (1-call)
        keep = (mass > 1e-12) & (last < 68)
        if not bool(keep.any()):
            break
        probs = p[keep, 1:]
        u = draws[ids[keep], depth] * probs.sum(1)
        nxt = (probs.cumsum(1) <= u[:, None]).sum(1).clamp_max(68)
        assert bool((nxt > last[keep]).all())
        ids, hands, mass, hist = ids[keep], hands[keep], mass[keep], hist[keep]
        hist.scatter_(1, nxt[:, None], 1)
        last = nxt
    assert torch.allclose(terminal.sum(1), torch.ones(n, device='cuda'), atol=3e-6)
    return {k: v.cpu().numpy() for k, v in dict(score=score, terminal=terminal,
            reach=reach, actions=actions, contexts=contexts, tv=tv).items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--iteration', type=int, default=10500)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--games', type=int, default=65536)
    a = ap.parse_args()
    torch.set_num_threads(2)
    t = time.time()
    old = SuffixPolicy('artifacts/cfr69_opening_rollout_bench_20261020/base_policy',
        'artifacts/cfr69_nested_meta_20261021/solve_m10/snapshot_06000',
        'artifacts/cfr69_r_meta_20261024/solve_r06/snapshot_02000')
    snap = a.run/'snapshots'/f'{a.iteration:08d}i'
    new = SuffixPolicy(snap/'average_policy', snap, snap)
    pairs, w = deal_distribution(old.spec, old.engine.hands)
    joint = np.zeros((126, 126))
    joint[pairs[:, 0], pairs[:, 1]] = w
    handlaw = joint.sum(1)
    families = ['RankHigh', 'Pair', 'TwoPair', 'Trips', 'FullHouse', 'Quads']
    from liars_poker.env import Rules
    claims = Rules(old.spec).claims
    groups = [[i for i, (kind, _) in enumerate(claims) if kind == f] for f in families]
    result = dict(iteration=a.iteration, games=a.games, seed=202610269, batch=4096,
        families=families, groups=groups, claims=[str(x) for x in claims],
        policy_paths=dict(old_m=str(old.prefix.files[0]), new=str(snap)), opening={}, games_by_match={})
    op = [x.prefix.tables[0].cpu().numpy().astype(np.float64) for x in (old, new)]
    contexts = op[0].T @ joint
    for label, policy, opening in zip(('old', 'new'), (old, new), op):
        marginal = handlaw @ opening
        first = policy.prefix.tables[2].cpu().numpy()
        p2first = np.einsum('ch,cha->a', contexts, first)
        result['opening'][label] = dict(claim_mass=marginal.tolist(),
            family_mass=[float(marginal[g].sum()) for g in groups],
            p2_first_on_old_opening=p2first.tolist())
    delta = op[1]-op[0]
    tv = abs(delta).sum(1)/2
    result['opening']['mean_hand_tv'] = float(handlaw @ tv)
    result['opening']['largest_hand_changes'] = [dict(hand=list(map(int,old.engine.hands[h])),
        chance=float(handlaw[h]), tv=float(tv[h]),
        old_family=[float(op[0][h,g].sum()) for g in groups],
        new_family=[float(op[1][h,g].sum()) for g in groups]) for h in np.argsort(handlaw*tv)[-10:][::-1]]
    all_samples = {}
    for label, p1, p2 in [('old_old',old,old),('new_old',new,old),
                          ('old_new',old,new),('new_new',new,new)]:
        rng = np.random.default_rng(result['seed'])
        pieces = []
        action = np.zeros((70,70)); context = np.zeros((4,2,70)); tv = np.zeros(4)
        for at in range(0,a.games,4096):
            n = min(4096,a.games-at)
            deal = pairs[rng.choice(len(pairs),n,p=w)]
            draws = rng.random((n,70),dtype=np.float32)
            b = behavior(p1,p2,deal,draws,new if label=='old_old' else None)
            if at == 0:
                ref = play(p1,0,deal,draws,other=p2)
                assert np.allclose(b['score'],ref,atol=1e-6), np.max(abs(b['score']-ref))
            terminal = b['terminal']; reach = b['reach']
            end_buckets = np.stack([terminal[:,1].copy(),terminal[:,2:4].sum(1),
                terminal[:,4:6].sum(1),terminal[:,6:8].sum(1),terminal[:,8:].sum(1)],1)
            samples = np.column_stack([b['score'],terminal@np.arange(70),reach[:,4],
                reach[:,5],end_buckets])
            pieces.append(samples); action+=b['actions'];context+=b['contexts'];tv+=b['tv']
        x = np.concatenate(pieces).astype(np.float64);all_samples[label]=x
        result['games_by_match'][label] = dict(stats=summary(x),
            columns=['p1_win','mean_claims','p1_third_reach','p2_third_reach',
                     'end_p1_decision1','end_p1_decision2','end_p1_decision3','end_p1_decision4','end_p1_decision5plus'],
            action_mass_by_depth=(action/a.games).tolist())
        if label=='old_old':
            denom=context[:,0].sum(1)
            result['common_old_contexts']=dict(action_mass=(context/denom[:,None,None]).tolist(),
                mean_tv=(tv/denom).tolist(), reach=(denom/a.games).tolist())
        print(label,json.dumps(result['games_by_match'][label]['stats']),flush=True)
    result['paired_changes']={k:summary(v-all_samples['old_old']) for k,v in all_samples.items() if k!='old_old'}
    result['evaluations']=[e for line in (a.run/'evaluations.jsonl').read_text().splitlines()
        if (e:=json.loads(line))['iteration']<=a.iteration]
    root=a.run/'evaluations'
    total = sum(np.load(root/f'{a.iteration:08d}i'/f'P{s}_fresh_D1_samples.npy').astype(float)
        -np.load(root/'baseline'/f'P{s}_fresh_D1_samples.npy').astype(float) for s in (1,2))
    result['combined_d1_paired_improvement']=summary(total)
    result['seconds']=time.time()-t
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2))
    print('DONE',a.out,result['seconds'],flush=True)


if __name__=='__main__':
    main()
