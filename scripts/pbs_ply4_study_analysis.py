"""Pure allocation helpers for the isolated ply-4 study."""
import hashlib
import torch


def public_fold(lo, hi):
    hs = [int(l) | (int(h) << 62) for l, h in zip(lo, hi)]
    return torch.tensor([int.from_bytes(hashlib.blake2b(str(h).encode(), digest_size=8).digest(), 'little') % 8 for h in hs])


def normalized(w, mask):
    z = w * mask
    return z / z.sum().clamp_min(1e-30)


def fresh_weights(data, mask):
    result = torch.zeros(len(mask))
    for z in range(4):
        group = mask & (data['zone'] == z)
        for k in (0, 1):
            take = group & (data['query_kind'] == k)
            if bool(take.any()):
                result[take] = 1/int(take.sum())
        if bool(group.any()):
            result[group] /= result[group].sum()
    return result/result.sum().clamp_min(1e-30)


def arm_weights(base, ply, is_fresh, fresh, train, calibration, arm, fresh_fraction=.5):
    """Same calibration objective, matched ply-4 mass for both interventions."""
    result = torch.zeros(len(base))
    old_train = train & ~is_fresh & (ply > 0)
    old = normalized(base, old_train)
    new = normalized(fresh, train & is_fresh)
    target_mass = fresh_fraction + (1-fresh_fraction)*old[ply == 4].sum()
    if arm == 'historical_refit':
        result += old
    elif arm == 'historical_ply4_boost':
        result += target_mass*normalized(base, old_train & (ply == 4))
        result += (1-target_mass)*normalized(base, old_train & (ply != 4))
    elif arm == 'fresh_ply4':
        result += (1-fresh_fraction)*old + fresh_fraction*new
    else:
        raise ValueError(arm)
    result += .5*normalized(base, calibration & ~is_fresh & (ply > 0))
    result += .5*normalized(fresh, calibration & is_fresh)
    return result
