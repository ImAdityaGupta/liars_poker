"""Figures for the six-ply policy-anatomy and spike study (CPU only, local data).

Input: artifacts/pbs_uniform_six_20261129/policy_anatomy_20261201/anatomy.npz
written by scripts/extract_pbs_six_policy_anatomy.py from a copied upper.trace.
Output: docs/figures/pbs_six_anatomy_*.png and docs/data/pbs_six_policy_anatomy_20261201.json.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT/'artifacts/pbs_uniform_six_20261129/policy_anatomy_20261201/anatomy.npz'
FIG = ROOT/'docs/figures'
DATA = ROOT/'docs/data/pbs_six_policy_anatomy_20261201.json'
K = 69
OFFSETS = [K*c - c*(c-1)//2 for c in range(K)]
RESET = 2262

# Palette (validated reference instance): categorical order, sequential blue, diverging blue<->red.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647')
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
SEQ = LinearSegmentedColormap.from_list('seq', ['#f5f9ff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
DIV = LinearSegmentedColormap.from_list('div', ['#1757ac', '#6aabf1', '#efefef', '#f38b8b', '#b3261e'])

plt.rcParams.update({
    'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'text.color': INK,
    'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': .6, 'legend.frameon': False,
    'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'font.family': 'DejaVu Sans'})


def claim_name(c):
    """0-based claim index -> short label."""
    if c < 6: return f'High {c+1}'
    if c < 12: return f'Pair {c-5}'
    if c < 27:
        pairs = [(lo, hi) for hi in range(2, 7) for lo in range(1, hi)]
        lo, hi = pairs[c-12]; return f'2P {hi}{hi}{lo}{lo}'
    if c < 33: return f'Trips {c-26}'
    if c < 63:
        houses = [(t, p) for t in range(1, 7) for p in range(1, 7) if p != t]
        t, p = houses[c-33]; return f'FH {t}{t}{t}{p}{p}'
    return f'Quads {c-62}'


def category(c):
    if c < 6: return 'high'
    if c < 12: return 'pair'
    if c < 27: return 'twopair'
    if c < 33: return 'trips'
    if c < 63: return 'fullhouse'
    return 'quads'


def save(fig, name):
    fig.savefig(FIG/f'pbs_six_anatomy_{name}.png', dpi=150)
    plt.close(fig)


def load():
    z = np.load(SRC)
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- shared derived data
def derive(z):
    d = z['d']; w1 = d.sum(1); w2 = d.sum(0)
    P = z['p1_root']; n = len(P)
    agg = np.einsum('tch,h->tc', P, w1)*100                     # % of all deals, current iterate
    cnt = z['counts'].astype(int)
    shape = np.array([''.join(map(str, sorted([x for x in r if x], reverse=True))) for r in cnt])
    hands = np.array([''.join(str(r+1)*k for r, k in enumerate(x)) for x in cnt])
    big = agg[:, 12:63].sum(1); low = agg[:, :5].sum(1)
    events = []
    for t in range(60, n-3):
        win = big[max(0, t-60):t+60]
        if big[t] == win.max() and big[t] > 4*np.median(big[max(0, t-60):max(1, t-10)]):
            events.append(t)                                    # record index; update = t+1
    L1 = np.r_[np.nan, (np.abs(np.diff(P, axis=0)).sum(1)@w1)]   # P1 root movement per update
    return dict(d=d, w1=w1, w2=w2, P=P, n=n, agg=agg, cnt=cnt, shape=shape, hands=hands,
                big=big, low=low, events=events, L1=L1, S=z['new_avg0'], A1=z['new_avg1'],
                old0=z['old_avg0'], truth=z['truth'], mp=z['move_prior'], sp=z['support_p2'],
                resp=z['resp'])


SHAPES = [('11111', 'No pair'), ('2111', 'One pair'), ('221', 'Two pair'),
          ('311', 'Trips'), ('32', 'Full house'), ('41', 'Quads')]
OPEN_GROUPS = ['High 1–5', 'High 6', 'Pair 1', 'Pair 2', 'Pair 3', 'Pair 4', 'Pair 5', 'Pair 6',
               '2P / trips / FH', 'Quads']


def open_groups(S):
    """(69, h) -> (10, h) opening groups."""
    return np.vstack([S[:5].sum(0), S[5], *S[6:12], S[12:63].sum(0), S[63:].sum(0)])


def p2_block(A1, c):
    q = A1[OFFSETS[c]:OFFSETS[c]+K-c]
    cols = [None]+list(range(c+1, K))                           # None = CALL, else 0-based claim
    return q, cols


def posterior(S, d, c):
    post = S[c]@d
    return post/post.sum()


def pct_axis(ax, which='y'):
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f'{v:g}%')
    (ax.yaxis if which == 'y' else ax.xaxis).set_major_formatter(fmt)


# ============================================================================= PART A: spikes
def fig_timeline(D, out):
    x = np.arange(1, D['n']+1)
    ev = D['events']
    fig = plt.figure(figsize=(13, 8.2), layout='constrained')
    gs = fig.add_gridspec(2, 2, height_ratios=[1.7, 1])
    ax = fig.add_subplot(gs[0, :])
    ax.plot(x, D['low'], color=BLUE, lw=1.3, label='Open High 1–5 (current iterate)')
    ax.plot(x, D['big'], color=ORANGE, lw=1.0, label='Open two pair / trips / full house (current iterate)')
    ax.set_yscale('log'); ax.set_ylim(.004, 60); ax.set_xlim(100, D['n']+5); pct_axis(ax)
    for e in ev:
        ax.axvline(e+1, color=INK2, lw=.6, alpha=.35, zorder=0)
    for a, b in zip(ev[:-1], ev[1:]):
        ax.annotate('', xy=(b+1, 30), xytext=(a+1, 30), arrowprops=dict(arrowstyle='<->', color=INK2, lw=.8))
        ax.text((a+b)/2+1, 36, f'{b-a}', ha='center', va='bottom', fontsize=8.5, color=INK2)
    ax.axvline(RESET+.5, color=VIOLET, ls=':', lw=1.4)
    ax.text(RESET+8, 6, 'average reset\n(regrets kept)', color=VIOLET, fontsize=8)
    ax.set(title='Every spike is the same event: dormant openings wake up together, then decay',
           xlabel='Completed CFR+ update', ylabel='Share of all opening deals (log scale)')
    ax.grid(alpha=.5); ax.legend(loc='lower left', fontsize=9)
    ax.text(.995, .985, 'Numbers between arrows: updates between spikes', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=8, color=INK2)
    ax2 = fig.add_subplot(gs[1, 0])
    iv = np.diff(ev); centers = np.array(ev[1:])+1
    ax2.bar(centers, iv, width=40, color=BLUE, edgecolor='white')
    for c, v in zip(centers, iv): ax2.text(c, v+5, str(v), ha='center', fontsize=8.5, color=INK)
    ax2.set(title='Gap since the previous spike', xlabel='Update of spike', ylabel='Updates', ylim=(0, 390))
    ax2.grid(axis='y', alpha=.5)
    ax3 = fig.add_subplot(gs[1, 1])
    peaks = [D['low'][e-3:e+8].max() for e in ev]
    floors = [D['low'][e-40:e-8].min() for e in ev]
    ax3.plot(np.array(ev)+1, peaks, 'o-', color=BLUE, ms=6, lw=1.4, label='Peak of the spike')
    ax3.plot(np.array(ev)+1, floors, 's-', color=AQUA, ms=6, lw=1.4, label='Floor just before it')
    ax3.set_yscale('log'); pct_axis(ax3)
    ax3.set(title='High 1–5 share: floor before vs. peak of each spike', xlabel='Update of spike',
            ylabel='Share of deals (log)')
    ax3.grid(alpha=.5); ax3.legend(fontsize=8.5)
    save(fig, 'spike_timeline')
    out['spikes'] = dict(peak_updates=[e+1 for e in ev], intervals=iv.tolist(),
                         peak_high15_pct=[round(float(p), 3) for p in peaks],
                         floor_high15_pct=[round(float(f), 3) for f in floors])


def fig_zoom(D, out):
    e = D['events'][-1]
    lags = np.arange(-30, 46); t = e+lags
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), layout='constrained')
    ax = axes[0]
    ax.plot(lags, D['L1'][t], color=BLUE, lw=1.6, label='P1 opening (all hands)')
    ax.plot(lags, D['mp'][t, 6:12].mean(1), color=ORANGE, lw=1.4, label='P2 reply to pair openings')
    ax.plot(lags, D['mp'][t, 0:5].mean(1), color=AQUA, lw=1.4, label='P2 reply to High 1–5 openings')
    ax.set_yscale('log')
    ax.set(title='How much each strategy moves per update', xlabel='Updates relative to the peak',
           ylabel='Deal-weighted L1 change (log)')
    on = slice(30-10, 30-2)
    g = np.exp(np.polyfit(lags[on], np.log(D['L1'][t][on]), 1)[0])
    ax.text(.03, .95, f'Take-off: ×{g:.2f} per update\n(doubles every {np.log(2)/np.log(g):.1f} updates)',
            transform=ax.transAxes, va='top', fontsize=9)
    ax.axvline(0, color=INK2, lw=.6, alpha=.5); ax.grid(alpha=.5); ax.legend(fontsize=8, loc='lower right')
    ax = axes[1]
    for (s, name), col in zip(SHAPES[:4], [BLUE, ORANGE, AQUA, YELLOW]):
        m = D['shape'] == s; ww = D['w1']*m
        y = 100*(D['P'][e-31:e+46, :5].sum(1)@ww)/ww.sum()
        pairmean = (y[1:]+y[:-1])/2                              # removes the update-to-update flicker
        ax.plot(lags, y[1:], color=col, lw=.6, alpha=.3)
        ax.plot(lags, pairmean, color=col, lw=1.8, label=name)
    ax.set_yscale('log'); pct_axis(ax)
    ax.set(title='Who wakes up: P(open High 1–5) by hand shape', xlabel='Updates relative to the peak',
           ylabel="Share of that shape's deals (log)")
    ax.text(.98, .03, 'thick: mean of consecutive updates; faint: raw', transform=ax.transAxes, ha='right',
            fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, lw=.6, alpha=.5); ax.grid(alpha=.5); ax.legend(fontsize=8.5, loc='upper left')
    fig.suptitle(f'Anatomy of the latest spike (peak of the burst at update {e+1:,}), one point per update',
                 fontsize=13, fontweight='bold')
    save(fig, 'spike_zoom')
    out['zoom'] = dict(peak_update=e+1, takeoff_growth_per_update=round(float(g), 3))


def flicker(x):
    """Size of the update-to-update zigzag: distance of x_t from the mean of its two neighbours."""
    f = np.full(len(x), np.nan); f[1:-1] = np.abs(x[1:-1]-(x[:-2]+x[2:])/2)
    return f


def fig_warning(D, out):
    ev = D['events']; e = ev[-1]
    x = D['sp'][:, :4].mean(1); f = flicker(x)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), layout='constrained', gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    t = np.arange(e-60, e+6); y = D['sp'][t, 2]
    even = (t+1) % 2 == 0
    ax.plot(t+1, y, color='#c2c2c2', lw=.8, zorder=1)
    ax.scatter(t[even]+1, y[even], s=16, color=ORANGE, zorder=2, label='even-numbered updates')
    ax.scatter(t[~even]+1, y[~even], s=16, color=BLUE, zorder=2, label='odd-numbered updates')
    ax.axvline(e+1, color=INK2, lw=.6, alpha=.5)
    ax.set(title='P2’s replies after High 3 split into two alternating states', xlabel='Completed CFR+ update',
           ylabel='Replies P2 uses per hand (deal-weighted)')
    ax.grid(alpha=.5); ax.legend(fontsize=8.5, loc='upper left')
    ax = axes[1]
    env = lambda a, b: np.array([np.nanmax(f[s:s+8]) for s in range(a, b, 8)])
    cols = ['#c2c2c2', '#9c9c9c', '#84b9f3', BLUE]
    done = list(zip(ev[-5:-1], ev[-4:]))
    for (a, b), col in zip(done, cols):
        y = env(a+4, b+4); xs = np.arange(4, b-a+4, 8)[:len(y)]
        ax.plot(xs, y, color=col, lw=1.4, marker='o', ms=3, label=f'cycle ending at {b+1:,}')
    a = ev[-1]; y = env(a+4, D['n']-1); xs = np.arange(4, D['n']-1-a, 8)[:len(y)]
    ax.plot(xs, y, color=ORANGE, lw=2.4, marker='o', ms=4, label=f'current cycle (since {a+1:,}; data to {D["n"]:,})')
    ax.set_yscale('log')
    ax.set(title='The zigzag grows through every cycle until take-off', xlabel='Updates since the previous spike',
           ylabel='Zigzag size, replies after High 1–4\n(max over 8 updates, log)')
    ax.grid(alpha=.5); ax.legend(fontsize=8.5, loc='upper left')
    fig.suptitle('Warning sign: an update-to-update zigzag in the rarely visited High 1–4 branches',
                 fontsize=13, fontweight='bold')
    save(fig, 'spike_warning')
    out['warning'] = dict(current_cycle_start=a+1, latest_update=int(D['n']),
                          current_envelope=[round(float(v), 3) for v in y])


def fig_fingerprint(D, out):
    ev = [e for e in D['events'] if e > 900]
    lags = np.arange(-15, 61)
    rows = ['High 1', 'High 2', 'High 3', 'High 4', 'High 5', 'High 6', 'Pair 1', 'Pair 2', 'Pair 3',
            'Pair 4', 'Pair 5', 'Pair 6', 'Two pair', 'Trips', 'Full house']
    def grouped(a):
        return np.hstack([a[:, :12], a[:, 12:27].sum(1, keepdims=True), a[:, 27:33].sum(1, keepdims=True),
                          a[:, 33:63].sum(1, keepdims=True)])
    stack = [grouped(D['agg'][e+lags])-grouped(D['agg'][e-30:e-15]).mean(0) for e in ev]
    M = np.mean(stack, 0).T
    fig, ax = plt.subplots(figsize=(12, 6), layout='constrained')
    lim = np.abs(M).max()
    im = ax.imshow(M, aspect='auto', cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim),
                   extent=[lags[0]-.5, lags[-1]+.5, len(rows)-.5, -.5])
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
    ax.axvline(0, color=INK, lw=.8, ls=':')
    cb = fig.colorbar(im, ax=ax, shrink=.85)
    cb.set_label('Change vs. pre-spike level\n(percentage points of all deals)')
    ax.set(xlabel='Updates relative to the spike peak',
           title=f'The same fingerprint every time: mean of {len(ev)} spikes (updates {ev[0]+1:,}–{ev[-1]+1:,})')
    save(fig, 'spike_fingerprint')
    win = M[:, 15:26]
    out['fingerprint'] = dict(events=[e+1 for e in ev], extreme_change_pp={
        r: round(float(win[i].max() if win[i].max() > -win[i].min() else win[i].min()), 3) for i, r in enumerate(rows)})


def fig_who(D, out):
    ev = [e for e in D['events'] if e > 900]
    n = len(SHAPES); low = np.zeros(n); big = np.zeros(n); deal = np.zeros(n)
    for e in ev:
        before = D['P'][e-25:e-15].mean(0); after = D['P'][e-2:e+3].mean(0)
        dl = np.clip(after[:5].sum(0)-before[:5].sum(0), 0, None)*D['w1']
        db = np.clip(after[12:63].sum(0)-before[12:63].sum(0), 0, None)*D['w1']
        for k, (s, _) in enumerate(SHAPES):
            m = D['shape'] == s
            low[k] += dl[m].sum()/dl.sum()/len(ev); big[k] += db[m].sum()/db.sum()/len(ev)
    for k, (s, _) in enumerate(SHAPES): deal[k] = D['w1'][D['shape'] == s].sum()
    fig, ax = plt.subplots(figsize=(10.5, 4.6), layout='constrained')
    xx = np.arange(n); wdt = .27
    for off, vals, col, lab in [(-wdt, deal, '#b5b5b5', 'Share of all deals'),
                                (0, low, BLUE, 'Share of the spike’s extra High 1–5'),
                                (wdt, big, ORANGE, 'Share of the spike’s extra two pair / trips / FH')]:
        bars = ax.bar(xx+off, 100*vals, wdt, color=col, edgecolor='white', label=lab)
        for r, v in zip(bars, vals):
            ax.text(r.get_x()+r.get_width()/2, 100*v+1, f'{100*v:.0f}', ha='center', fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([f'{name}\n({s})' for s, name in SHAPES])
    ax.set(ylabel='%', ylim=(0, 100),
           title=f'Which hands carry the spike? (mean over {len(ev)} spikes)')
    ax.legend(fontsize=9); ax.grid(axis='y', alpha=.5)
    save(fig, 'spike_who')
    out['spike_shares'] = {name: dict(deals=round(100*deal[k], 2), high15=round(100*low[k], 1),
                                      higher=round(100*big[k], 1)) for k, (_, name) in enumerate(SHAPES)}


def fig_cycle(D, out):
    ev = D['events']; e0, e1 = ev[-2], ev[-1]
    t = np.arange(e0-10, D['n'])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7), layout='constrained')
    ax = axes[0]
    ww = D['w1']
    for c, col, lab in [(0, BLUE, 'Open High 1'), (1, ORANGE, 'Open High 2'), (2, AQUA, 'Open High 3'),
                        (3, YELLOW, 'Open High 4'), (4, MAGENTA, 'Open High 5')]:
        ax.plot(t+1, 100*(D['P'][t, c]@ww), color=col, lw=1.4, label=lab)
    ax.set_yscale('log'); pct_axis(ax)
    ax.set_yticks([.02, .05, .1, .2, .5]); ax.set(title='Slow phase: each low opening fades towards zero', xlabel='Completed CFR+ update',
           ylabel='Share of all deals (log)')
    ax.grid(alpha=.5); ax.legend(fontsize=8.5, loc='center right')
    ax = axes[1]
    ax.plot(t+1, D['L1'][t], color=BLUE, lw=1.1, label='P1 opening movement')
    ax.plot(t+1, D['mp'][t, 0:5].mean(1), color=AQUA, lw=1.1, label='P2 reply movement after High 1–5')
    ax.set_yscale('log')
    ax.set(title='…then a sudden take-off, not a gradual build-up', xlabel='Completed CFR+ update',
           ylabel='Deal-weighted L1 change per update (log)')
    ax.grid(alpha=.5); ax.legend(fontsize=8.5)
    save(fig, 'spike_cycle')
    reach = [float(D['agg'][e-40:e-8, :5].sum(1).min()) for e in ev]
    out['cycle'] = dict(min_reach_high15_before_spike_pct=[round(r, 3) for r in reach])


def fig_schematic():
    fig, ax = plt.subplots(figsize=(11.5, 4.8), layout='constrained'); ax.axis('off')
    boxes = [(0.175, .66, '1  Pairs win the opening', 'Almost every hand opens Pair 3–6.\nHigh 1–5 regret is clipped at 0;\nthose branches stop being played.'),
             (0.5, .66, '2  Starved branches', 'Each of High 1–5 falls to ~0.05–0.1%\nof deals. P2’s regret there grows in\nproportion, so P2 barely learns there.'),
             (0.825, .66, '3  Zigzag, then take-off', 'P2’s replies there flip on alternate\nupdates; High 1–5 regains positive\nregret; reach grows ~×1.5 per update.'),
             (0.5, .17, '4  Correction and decay', 'With real reach, P2 adapts in those branches.\nHigh 1–5 regret drains back to zero\nover the next ~200 updates.')]
    for x, y, title, body in boxes:
        ax.add_patch(plt.Rectangle((x-.16, y-.15), .32, .30, transform=ax.transAxes, fc='#f2f7fd', ec=BLUE, lw=1.2))
        ax.text(x, y+.095, title, transform=ax.transAxes, ha='center', fontweight='bold', fontsize=10.5)
        ax.text(x, y-.035, body, transform=ax.transAxes, ha='center', va='center', fontsize=8.8, color=INK)
    arrow = dict(arrowstyle='-|>', color=INK2, lw=1.4)
    for a, b in [((.335, .66), (.34, .66)), ((.66, .66), (.665, .66)), ((.825, .51), (.66, .2)), ((.34, .2), (.175, .51))]:
        ax.annotate('', xy=b, xytext=a, xycoords='axes fraction', arrowprops=arrow)
    ax.text(.5, .99, 'Proposed cycle: a hypothesis consistent with the trace, not a proof', transform=ax.transAxes,
            ha='center', va='top', fontsize=11.5, fontweight='bold')
    save(fig, 'spike_schematic')


# ============================================================================= PART B: the policy
def fig_menu(D, out):
    S, w1, cnt = D['S'], D['w1'], D['cnt']
    claims = [5, 6, 7, 8, 9, 10, 11]
    fig, ax = plt.subplots(figsize=(11, 4.9), layout='constrained')
    cols = ['#cce3fd', '#84b9f3', '#2370cd', '#0e3d7e']; labs = ['holds 0', 'holds 1', 'holds 2', 'holds 3+']
    y = np.arange(len(claims)+2)
    names = []
    for row, c in enumerate(claims):
        r = c % 6; left = 0
        for k, (col, lab) in enumerate(zip(cols, labs)):
            m = (cnt[:, r] == k) if k < 3 else (cnt[:, r] >= 3)
            v = 100*(S[c]*w1*m).sum()
            ax.barh(row, v, left=left, color=col, edgecolor='white', label=lab if row == 0 else None)
            left += v
        ax.text(left+.4, row, f'{left:.1f}%', va='center', fontsize=9)
        names.append(claim_name(c))
    low = 100*(S[:5]@w1).sum(); rest = 100*(S[12:63]@w1).sum(); quads = 100*(S[63:]@w1).sum()
    for row, (v, name) in enumerate([(low, 'High 1–5'), (rest+quads, 'Two pair or higher')], start=len(claims)):
        ax.barh(row, v, color='#b5b5b5', edgecolor='white'); ax.text(v+.4, row, f'{v:.2f}%', va='center', fontsize=9)
        names.append(name)
    ax.set_yticks(y); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set(xlabel='Share of all opening deals (%)', xlim=(0, 40),
           title='What P1 opens, and how many cards of the named rank it actually holds')
    ax.legend(title='P1 holds of that rank', fontsize=8.5, title_fontsize=8.5, loc='lower right')
    ax.grid(axis='x', alpha=.5)
    save(fig, 'policy_menu')
    out['opening_pct'] = {claim_name(c): round(float(100*S[c]@w1), 3) for c in range(12)}
    out['opening_pct'].update({'Two pair..FH': round(float(rest), 3), 'Quads': round(float(quads), 3)})


def fig_holding(D, out):
    S, w1, cnt = D['S'], D['w1'], D['cnt']
    M = np.full((6, 5), np.nan); Hh = np.full(5, np.nan); freq = np.zeros(5)
    for r in range(6):
        for k in range(5):
            m = cnt[:, r] == k; ww = (w1*m).sum()
            if ww > 0: M[r, k] = 100*(S[6+r]*w1*m).sum()/ww
    for k in range(5):
        m = cnt[:, 5] == k; ww = (w1*m).sum(); freq[k] = ww
        if ww > 0: Hh[k] = 100*(S[5]*w1*m).sum()/ww
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout='constrained', gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axes[0]
    im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=100, aspect='auto')
    for r in range(6):
        for k in range(5):
            if not np.isnan(M[r, k]):
                ax.text(k, r, f'{M[r, k]:.0f}%', ha='center', va='center', fontsize=9.5,
                        color='white' if M[r, k] > 55 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels([f'{k}' for k in range(5)])
    ax.set_yticks(range(6)); ax.set_yticklabels([f'Pair {r+1}' for r in range(6)])
    ax.set(xlabel='Cards of that rank P1 holds', title='P(open Pair r | P1 holds k cards of rank r)')
    fig.colorbar(im, ax=ax, shrink=.85, format=PercentFormatter(100, decimals=0))
    ax = axes[1]
    ax.bar(range(4), Hh[:4], color=BLUE, edgecolor='white')
    for k in range(4): ax.text(k, Hh[k]+.3, f'{Hh[k]:.1f}%', ha='center', fontsize=9)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'{k}\n({100*freq[k]:.0f}% of deals)' for k in range(4)])
    ax.set(xlabel='Sixes P1 holds', ylabel='P(open High 6)', title='High 6 is opened by hands without a pair of sixes')
    pct_axis(ax); ax.grid(axis='y', alpha=.5)
    save(fig, 'policy_holding')
    out['holding_pair_matrix_pct'] = np.round(M, 2).tolist(); out['high6_by_sixes_pct'] = np.round(Hh, 2).tolist()


def fig_atlas(D, out):
    S, w1, cnt, shape = D['S'], D['w1'], D['cnt'], D['shape']
    G = open_groups(S)
    panels = []
    def rows_by(mask_fn, labels):
        R = []
        for lab, m in zip(labels, mask_fn):
            ww = w1*m; R.append(100*(G@ww)/ww.sum())
        return np.array(R)
    m0 = shape == '11111'
    panels.append(('No pair: which rank is missing?', rows_by([m0 & (cnt[:, r] == 0) for r in range(6)], None or [f'no {r+1}' for r in range(6)]),
                   [f'missing {r+1}' for r in range(6)]))
    m1 = shape == '2111'
    panels.append(('One pair: rank of the pair', rows_by([m1 & (cnt[:, r] == 2) for r in range(6)], range(6)),
                   [f'pair of {r+1}s' for r in range(6)]))
    m2 = shape == '221'
    tp = [(a, b) for b in range(1, 6) for a in range(b)]
    panels.append(('Two pair', rows_by([m2 & (cnt[:, a] == 2) & (cnt[:, b] == 2) for a, b in tp], tp),
                   [f'{b+1}{b+1}{a+1}{a+1}' for a, b in tp]))
    m3 = shape == '311'
    panels.append(('Trips: rank of the trips', rows_by([m3 & (cnt[:, r] == 3) for r in range(6)], range(6)),
                   [f'three {r+1}s' for r in range(6)]))
    m4 = shape == '32'
    panels.append(('Full house: rank of the trips', rows_by([m4 & (cnt[:, r] == 3) for r in range(6)], range(6)),
                   [f'three {r+1}s' for r in range(6)]))
    m5 = shape == '41'
    panels.append(('Four of a kind: rank', rows_by([m5 & (cnt[:, r] == 4) for r in range(6)], range(6)),
                   [f'four {r+1}s' for r in range(6)]))
    heights = [len(p[2]) for p in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 0.34*sum(heights)+6.2), layout='constrained',
                             gridspec_kw=dict(height_ratios=heights))
    for ax, (title, M, labels), (s, _) in zip(axes, panels, SHAPES):
        im = ax.imshow(M, cmap=SEQ, vmin=0, vmax=100, aspect='auto')
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if M[i, j] >= .5:
                    ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=8,
                            color='white' if M[i, j] > 55 else INK)
        ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=8.5)
        ax.set_xticks(range(len(OPEN_GROUPS))); ax.set_xticklabels(OPEN_GROUPS if ax is axes[-1] else [], fontsize=9)
        ax.set_title(f'{title}  ({100*w1[shape == s].sum():.1f}% of deals)', fontsize=10, loc='left')
        ax.tick_params(axis='x', top=ax is axes[0], labeltop=ax is axes[0], bottom=ax is axes[-1], labelbottom=ax is axes[-1])
        if ax is axes[0]: ax.set_xticklabels(OPEN_GROUPS, fontsize=9)
    fig.colorbar(im, ax=axes, shrink=.35, label='% of that row’s deals', format=PercentFormatter(100, decimals=0))
    fig.suptitle('Opening atlas: what each kind of hand opens (new average, updates 2,263–2,617)',
                 fontsize=13, fontweight='bold')
    save(fig, 'policy_atlas')


def fig_lone_six(D, out):
    S, w1, cnt, shape = D['S'], D['w1'], D['cnt'], D['shape']
    m1 = shape == '2111'
    fig, ax = plt.subplots(figsize=(11, 4.6), layout='constrained')
    xx = np.arange(5); wdt = .2
    rows = []
    for k, (has6, lab) in enumerate([(False, 'no six'), (True, 'one six')]):
        for j, (c, col) in enumerate([(11, BLUE), (10, ORANGE)]):
            vals = []
            for p in range(5):
                m = m1 & (cnt[:, p] == 2) & ((cnt[:, 5] == 1) if has6 else (cnt[:, 5] == 0))
                vals.append(100*(S[c]*w1*m).sum()/(w1*m).sum())
            rows.append(vals)
            off = (k*2+j-1.5)*wdt
            bars = ax.bar(xx+off, vals, wdt, color=col, alpha=1 if has6 else .45, edgecolor='white',
                          label=f'{claim_name(c)}, P1 has {lab}')
            for b, v in zip(bars, vals): ax.text(b.get_x()+b.get_width()/2, v+.8, f'{v:.0f}', ha='center', fontsize=7.5)
    ax.set_xticks(xx); ax.set_xticklabels([f'pair of {p+1}s' for p in range(5)])
    ax.set(ylabel='Probability of this opening', title='One-pair hands: a lone six pushes the bluff down from Pair 6 to Pair 5',
           ylim=(0, 80))
    pct_axis(ax); ax.grid(axis='y', alpha=.5); ax.legend(fontsize=8.5, ncol=2)
    save(fig, 'policy_lone_six')
    out['lone_six'] = dict(pair6_no6=np.round(rows[0], 1).tolist(), pair5_no6=np.round(rows[1], 1).tolist(),
                           pair6_one6=np.round(rows[2], 1).tolist(), pair5_one6=np.round(rows[3], 1).tolist())


def fig_reveal(D, out):
    S, w1, cnt = D['S'], D['w1'], D['cnt']
    claims = [5, 7, 8, 9, 10, 11]
    M = np.array([[(S[c]*w1*cnt[:, r]).sum()/(S[c]@w1) for r in range(6)] for c in claims])
    prior = 5/6
    fig, ax = plt.subplots(figsize=(9.5, 4.6), layout='constrained')
    lim = np.abs(M-prior).max()
    im = ax.imshow(M-prior, cmap=DIV, norm=TwoSlopeNorm(0, -lim, lim), aspect='auto')
    for i in range(len(claims)):
        for r in range(6):
            ax.text(r, i, f'{M[i, r]:.2f}', ha='center', va='center', fontsize=9.5,
                    color='white' if abs(M[i, r]-prior) > .6*lim else INK)
    ax.set_xticks(range(6)); ax.set_xticklabels([f'{r+1}s' for r in range(6)])
    ax.set_yticks(range(len(claims))); ax.set_yticklabels([f'after {claim_name(c)}' for c in claims])
    cb = fig.colorbar(im, ax=ax, shrink=.85); cb.set_label('Difference from the unconditional 0.83')
    ax.set(xlabel='Rank', title='What P2 learns: expected number of each rank in P1’s hand, given the opening')
    save(fig, 'policy_reveal')
    out['reveal_expected_counts'] = {claim_name(c): np.round(M[i], 3).tolist() for i, c in enumerate(claims)}


def fig_truth(D, out):
    S, d, T, A1, cnt = D['S'], D['d'], D['truth'], D['A1'], D['cnt']
    claims = [5, 7, 8, 9, 10, 11]
    own, true, true_call, call = [], [], [], []
    for c in claims:
        pc = S[c][:, None]*d; m = pc.sum(); q, _ = p2_block(A1, c); cl = q[0][None, :]
        need = 1 if c < 6 else 2
        own.append(100*(S[c]*D['w1']*(cnt[:, c % 6] >= need)).sum()/(S[c]@D['w1']))
        true.append(100*(pc*T[:, :, c]).sum()/m)
        call.append(100*(pc*cl).sum()/m)
        true_call.append(100*(pc*cl*T[:, :, c]).sum()/(pc*cl).sum() if (pc*cl).sum() > 1e-9 else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), layout='constrained', gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]; xx = np.arange(len(claims)); wdt = .26
    for off, vals, col, lab in [(-wdt, own, '#84b9f3', 'True from P1’s own five cards'),
                                (0, true, BLUE, 'True on all ten cards'),
                                (wdt, true_call, RED, 'True on all ten cards, when P2 calls')]:
        bars = ax.bar(xx+off, vals, wdt, color=col, edgecolor='white', label=lab)
        for b, v in zip(bars, vals):
            if not np.isnan(v): ax.text(b.get_x()+b.get_width()/2, v+1, f'{v:.0f}', ha='center', fontsize=8)
    ax.set_xticks(xx); ax.set_xticklabels([claim_name(c) for c in claims])
    ax.set(ylim=(0, 105), ylabel='% of times this opening is made', title='How honest are the openings?')
    ax.legend(fontsize=8.5, loc='lower left'); ax.grid(axis='y', alpha=.5)
    ax = axes[1]
    bars = ax.bar(xx, call, .55, color=RED, edgecolor='white')
    for b, v in zip(bars, call): ax.text(b.get_x()+b.get_width()/2, v+.3, f'{v:.1f}%', ha='center', fontsize=8.5)
    ax.set_xticks(xx); ax.set_xticklabels([claim_name(c) for c in claims], fontsize=8.5)
    ax.set(ylabel='P2 calls immediately', title='P2 rarely calls an opening', ylim=(0, 15))
    pct_axis(ax); ax.grid(axis='y', alpha=.5)
    save(fig, 'policy_truth')
    out['truth'] = {claim_name(c): dict(own_cards=round(own[i], 1), all_cards=round(true[i], 1),
                                        when_called=None if np.isnan(true_call[i]) else round(true_call[i], 1),
                                        call=round(call[i], 2)) for i, c in enumerate(claims)}


def response_groups(c):
    r = c % 6+1
    if c == 5:
        return ['Call', 'Pair 1–2', 'Pair 3', 'Pair 4', 'Pair 5', 'Pair 6', 'Two pair or higher'], \
            lambda col: 0 if col is None else (1 if col in (6, 7) else (col-6 if 8 <= col <= 11 else 6))
    names = ['Call', 'Higher pair', 'Two pair using the claimed rank', 'Other two pair', 'Trips', 'Full house', 'Quads']
    def g(col):
        if col is None: return 0
        if col < 12: return 1
        if col < 27:
            pairs = [(lo, hi) for hi in range(2, 7) for lo in range(1, hi)]
            return 2 if r in pairs[col-12] else 3
        if col < 33: return 4
        if col < 63: return 5
        return 6
    return names, g


def fig_response(D, out):
    S, d, A1, cnt = D['S'], D['d'], D['A1'], D['cnt']
    claims = [5, 8, 9, 10, 11]
    fig, axes = plt.subplots(1, len(claims), figsize=(17, 5.2), layout='constrained', sharey=False)
    palette = [RED, '#84b9f3', BLUE, '#0e3d7e', AQUA, YELLOW, VIOLET]
    pal_h6 = [RED, '#cce3fd', '#84b9f3', '#519ced', '#2370cd', '#0e3d7e', VIOLET]
    summary = {}
    for ax, c in zip(axes, claims):
        q, cols = p2_block(A1, c); post = posterior(S, d, c); names, g = response_groups(c)
        r = c % 6; ks = [k for k in range(4) if (post*(cnt[:, r] == k)).sum() > 1e-4]
        M = np.zeros((len(names), len(ks))); share = []
        for j, k in enumerate(ks):
            m = cnt[:, r] == k; pk = (post*m).sum(); share.append(pk)
            marg = q@(post*m/pk)
            for a, col in enumerate(cols): M[g(col), j] += marg[a]*100
        bottom = np.zeros(len(ks)); pal = pal_h6 if c == 5 else palette
        for i, name in enumerate(names):
            ax.bar(range(len(ks)), M[i], bottom=bottom, color=pal[i], edgecolor='white', width=.75, label=name)
            for j in range(len(ks)):
                if M[i, j] >= 6:
                    ax.text(j, bottom[j]+M[i, j]/2, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=8,
                            color='white' if pal[i] in (RED, BLUE, '#0e3d7e', VIOLET, '#2370cd') else INK)
            bottom += M[i]
        ax.set_xticks(range(len(ks))); ax.set_xticklabels([f'{k}\n{100*s:.0f}%' for k, s in zip(ks, share)])
        ax.set_xlabel(f'{r+1}s P2 holds\n(share of P2 hands)', fontsize=9)
        ax.set_title(f'After {claim_name(c)}', fontsize=11); ax.set_ylim(0, 100); pct_axis(ax)
        if c in (5, 11): ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2)
        summary[claim_name(c)] = {f'holds_{k}': {n: round(float(M[i, j]), 2) for i, n in enumerate(names)} for j, k in enumerate(ks)}
    fig.suptitle('P2’s first reply depends mostly on how many cards of the claimed rank it holds',
                 fontsize=13, fontweight='bold')
    save(fig, 'policy_response')
    out['response_by_holding'] = summary


def fig_lines(D, out):
    S, d, A1 = D['S'], D['d'], D['A1']
    lines = []
    for c in range(K):
        m1 = S[c]@d                                              # joint mass over P2 hands
        if m1.sum() < 1e-5: continue
        q, cols = p2_block(A1, c)
        for a, col in enumerate(cols):
            p = float((q[a]*m1).sum())
            if p > 1e-4: lines.append((p, claim_name(c), 'Call' if col is None else claim_name(col)))
    lines.sort(reverse=True); top = lines[:18]
    fig, ax = plt.subplots(figsize=(10, 6.2), layout='constrained')
    cat_col = {'Call': RED}
    for i, (p, a, b) in enumerate(top):
        col = RED if b == 'Call' else (BLUE if b.startswith('Pair') else (ORANGE if b.startswith('2P') else AQUA))
        ax.barh(i, 100*p, color=col, edgecolor='white')
        ax.text(100*p+.1, i, f'{100*p:.1f}%', va='center', fontsize=8.5)
    ax.set_yticks(range(len(top))); ax.set_yticklabels([f'{a}  →  {b}' for _, a, b in top])
    ax.invert_yaxis(); ax.grid(axis='x', alpha=.5)
    ax.set(xlabel='Share of all deals', title='The 18 most common first two claims (P1 opening → P2 reply)')
    pct_axis(ax, 'x')
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label='P2 calls'), Patch(color=BLUE, label='P2 raises to a pair'),
                       Patch(color=ORANGE, label='P2 raises to two pair')], fontsize=8.5, loc='lower right')
    save(fig, 'policy_lines')
    out['top_lines'] = [dict(opening=a, reply=b, pct=round(100*p, 3)) for p, a, b in top]
    out['top_lines_cover_pct'] = round(100*sum(p for p, _, _ in top), 2)


def fig_stability(D, out):
    S, w1, old, P = D['S'], D['w1'], D['old0'], D['P']
    cur = P[-1]
    G = lambda X: 100*(open_groups(X)@w1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), layout='constrained', gridspec_kw=dict(width_ratios=[1.5, 1]))
    ax = axes[0]; xx = np.arange(len(OPEN_GROUPS)); wdt = .27
    for off, X, col, lab in [(-wdt, old, '#b5b5b5', 'Old average (updates 1–2,262)'),
                             (0, S, BLUE, 'New average (2,263–2,617)'),
                             (wdt, cur, ORANGE, 'Current iterate at 2,617')]:
        ax.bar(xx+off, G(X), wdt, color=col, edgecolor='white', label=lab)
    ax.set_xticks(xx); ax.set_xticklabels(OPEN_GROUPS, rotation=30, ha='right')
    ax.set(ylabel='Share of all deals (%)', title='Opening mix under three snapshots'); ax.grid(axis='y', alpha=.5)
    ax.legend(fontsize=8.5)
    ax = axes[1]
    tv_old = .5*np.abs(S-old).sum(0); tv_cur = .5*np.abs(S-cur).sum(0)
    bins = np.linspace(0, .15, 31)
    ax.hist(100*tv_old, bins=100*bins, weights=100*w1, color='#b5b5b5', alpha=.9, label=f'vs old average (mean {100*tv_old@w1:.1f}pp)')
    ax.hist(100*tv_cur, bins=100*bins, weights=100*w1, color=ORANGE, alpha=.65, label=f'vs current iterate (mean {100*tv_cur@w1:.1f}pp)')
    ax.set(xlabel='Per-hand total-variation distance from the new average (pp)', ylabel='% of deals',
           title='How far other snapshots are, hand by hand'); ax.legend(fontsize=8.5); ax.grid(axis='y', alpha=.5)
    save(fig, 'policy_stability')
    out['stability'] = dict(tv_vs_old_pp=round(float(100*tv_old@w1), 2), tv_vs_current_pp=round(float(100*tv_cur@w1), 2))


def main():
    z = load(); D = derive(z); out = dict(source='upper.trace copy through update %d' % D['n'],
                                         new_window=f'updates 2263-{D["n"]}')
    for f in (fig_timeline, fig_zoom, fig_warning, fig_fingerprint, fig_who, fig_cycle):
        f(D, out)
    fig_schematic()
    for f in (fig_menu, fig_holding, fig_atlas, fig_lone_six, fig_reveal, fig_truth, fig_response, fig_lines, fig_stability):
        f(D, out)
    DATA.write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(json.dumps(out, indent=1)[:6000])


if __name__ == '__main__':
    main()
