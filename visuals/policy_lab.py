"""Policy Lab — inspect a saved policy's strategy and ranges.

Pick a public history by clicking claims (they must increase, so the set of
clicked claims is the history). For the player to act you see:

  * Strategy table: hands x actions, coloured by probability. Rows are every
    private hand for small games, or the most likely hands for large ones;
    columns are CALL plus the actions that carry real probability.
  * Ranges for both players, combination-weighted (suit multiplicity) and,
    optionally, with blockers from a hand you choose.
  * Actions on the calculator: each claim button shaded by how often the
    player to act makes it, averaged over their range or for one chosen hand.
  * Optional comparison against a second policy for the same game.

Run:  streamlit run visuals/policy_lab.py
"""

from __future__ import annotations

import numpy as np
import streamlit as st

st.set_page_config(page_title="Liar's Poker · Policy Lab", layout="wide", initial_sidebar_state="collapsed")

import arena_backend as ab  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402

MAX_ROWS = 40          # strategy-table rows shown at most
MIN_COL_MASS = 0.01    # a column is shown if some row plays it at least this often


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------

class Lab:
    def __init__(self) -> None:
        self.policy = None
        self.spec = None
        self.path = ""
        self.policy_b = None
        self.path_b = ""
        self.history: list[int] = []
        self.focus: int | None = None      # hand index whose strategy is shown on the calculator
        self.blocker: int | None = None    # hand index treated as known cards (blockers)
        self.rows = "range"                # "range" (by actor's range) or "all" (every hand, deal-weighted)
        self.error = ""
        self.last_nonce = None

    def load(self, path: str, slot: str = "a") -> None:
        path = path.strip().strip('"')
        try:
            pol, spec = ab.cached_policy(ab.os.path.normpath(path))
        except Exception as exc:
            self.error = f"Could not load policy: {exc}"
            return
        self.error = ""
        if slot == "b":
            if self.spec is not None and spec != self.spec:
                self.error = "Comparison policy is for a different game."
                return
            self.policy_b, self.path_b = pol, path
            return
        same_game = self.spec == spec
        self.policy, self.spec, self.path = pol, spec, path
        if not same_game:
            self.history, self.focus, self.blocker = [], None, None
            self.policy_b, self.path_b = None, ""

    def apply(self, action) -> None:
        if not action:
            return
        nonce = action.get("nonce")
        if nonce is not None and nonce == self.last_nonce:
            return
        self.last_nonce = nonce
        kind = action.get("type")
        if kind == "load":
            self.load(str(action.get("path", "")), action.get("slot", "a"))
        elif kind == "rescan":
            ab.discover_policies.clear()
        elif kind == "unload_b":
            self.policy_b, self.path_b = None, ""
        elif self.policy is None:
            return
        elif kind == "toggle":
            idx = int(action["idx"])
            hist = set(self.history)
            hist.symmetric_difference_update({idx})
            self.history = sorted(hist)
        elif kind == "back":
            self.history = self.history[:-1]
        elif kind == "clear":
            self.history = []
        elif kind == "focus":
            v = action.get("hand")
            self.focus = None if v is None or v == self.focus else int(v)
        elif kind == "blocker":
            v = action.get("hand")
            self.blocker = None if v is None or v == self.blocker else int(v)
        elif kind == "rows" and action.get("value") in ("range", "all"):
            self.rows = action["value"]

    # ---- data for the page ------------------------------------------------
    def payload(self) -> dict:
        base = {"loaded": self.policy is not None, "error": self.error, "presets": ab.discover_policies(),
                "policy_path": self.path, "path_b": self.path_b, "default_path": ab.DEFAULT_POLICY}
        if self.policy is None:
            return base
        spec = self.spec
        cat = ab.claim_catalog(spec)
        hands, counts, prior = ab.hand_space(spec)
        hist = tuple(self.history)
        actor = len(hist) % 2
        given = hands[self.blocker] if self.blocker is not None else ()

        strat = ab.strategy_matrix(self.policy, spec, hist)             # (H, A)
        rng_actor = ab.range_of(self.policy, spec, hist, actor, given)
        rng_other = ab.range_of(self.policy, spec, hist, 1 - actor, given)
        legal_cols = np.flatnonzero(strat.sum(axis=0) > 0)
        terminal = len(legal_cols) == 0

        # row weights: actor's range, or plain deal weights
        if self.rows == "all":
            w = prior * (ab.blocked_prior(spec, tuple(sorted(given))) > 0 if given else 1)
            w = w / w.sum()
        else:
            w = rng_actor
        order = [i for i in np.argsort(-w) if w[i] > 0][:MAX_ROWS]
        order.sort(key=lambda i: tuple(-x for x in sorted(counts[i][1:].nonzero()[0] + 1, reverse=True)))
        order = sorted(order, key=lambda i: ab.hand_label(spec, hands[i]), reverse=True)

        avg = (w[:, None] * strat).sum(axis=0) if not terminal else np.zeros(strat.shape[1])
        rows_strat = strat[order]
        shown = [c for c in legal_cols if c == 0 or rows_strat[:, c].max() >= MIN_COL_MASS or avg[c] >= MIN_COL_MASS]

        compare = None
        if self.policy_b is not None and not terminal:
            sb = ab.strategy_matrix(self.policy_b, spec, hist)
            rb = ab.range_of(self.policy_b, spec, hist, actor, given)
            avg_b = (rb[:, None] * sb).sum(axis=0)
            tv = 0.5 * np.abs(strat - sb)[:, legal_cols].sum(axis=1)  # per-hand total variation
            compare = {
                "avg": [round(float(x), 4) for x in avg_b],
                "tv": round(float((w * tv).sum()), 4),
                "rows": [[round(float(x), 3) for x in sb[i]] for i in order],
                "row_tv": [round(float(tv[i]), 3) for i in order],
            }

        focus_row = None
        if self.focus is not None and not terminal:
            focus_row = [round(float(x), 4) for x in strat[self.focus]]

        col_label = lambda c: "Call" if c == 0 else cat[c - 1]["label"]  # noqa: E731
        col_short = lambda c: "CALL" if c == 0 else (  # noqa: E731
            "·".join(str(r) * n for r, n in cat[c - 1]["need"]))

        def rng_block(r):
            summ = ab.range_summary(spec, r, top=12)
            return summ

        return {
            **base,
            "spec": {"ranks": spec.ranks, "suits": spec.suits, "hand_size": spec.hand_size, "n_claims": len(cat),
                     "kinds": [{"kind": k, "name": ab.KIND_NAMES[k], "code": ab.KIND_CODES[k]} for k in spec.claim_kinds
                               if any(c["kind"] == k for c in cat)], "claim_kinds": list(spec.claim_kinds)},
            "policy_kind": type(self.policy).__name__,
            "policy_kind_b": type(self.policy_b).__name__ if self.policy_b is not None else None,
            "claims": list(cat),
            "history": list(hist),
            "history_labels": [cat[a]["label"] for a in hist],
            "actor": actor,
            "terminal": terminal,
            "n_hands": len(hands),
            "rows_mode": self.rows,
            "cols": [{"c": int(c), "label": col_label(c), "short": col_short(c), "avg": round(float(avg[c]), 4),
                      "avg_b": compare["avg"][c] if compare else None} for c in shown],
            "rows": [{"i": int(i), "label": ab.hand_label(spec, hands[i]), "w": round(float(w[i]), 4),
                      "p": [round(float(strat[i, c]), 3) for c in shown],
                      "pb": [compare["rows"][k][c] for c in shown] if compare else None,
                      "tv": compare["row_tv"][k] if compare else None}
                     for k, i in enumerate(order)],
            "rows_total": int((w > 0).sum()),
            "range_actor": rng_block(rng_actor),
            "range_other": rng_block(rng_other),
            "avg_all": [round(float(x), 4) for x in avg],
            "focus": self.focus,
            "focus_label": ab.hand_label(spec, hands[self.focus]) if self.focus is not None else None,
            "focus_row": focus_row,
            "blocker": self.blocker,
            "blocker_label": ab.hand_label(spec, hands[self.blocker]) if self.blocker is not None else None,
            "compare_tv": compare["tv"] if compare else None,
            "mine": [[r, int(counts[self.blocker][r]) if self.blocker is not None else 0] for r in range(1, spec.ranks + 1)],
            "hand_list": [[int(i), ab.hand_label(spec, h)] for i, h in sorted(enumerate(hands), key=lambda t: ab.hand_label(spec, t[1]), reverse=True)],
        }


# --------------------------------------------------------------------------
# Board
# --------------------------------------------------------------------------

CSS = r"""
:host { --bg:#0f1220; --panel:#171b2e; --panel2:#1f2440; --line:#2a3155; --ink:#e9ecf8; --soft:#8b93b8; --a:#f5c542; --b:#58c4ff; --bad:#ff6f5b;
  font-family:'Inter',system-ui,sans-serif;
  --cc-bg:#262c4d; --cc-fg:var(--ink); --cc-border:#343c66; --cc-radius:6px; --cc-font:'JetBrains Mono',monospace; --cc-weight:700;
  --cc-fs:14px; --cc-h:30px; --cc-w:44px; --cc-hover-bg:#323a66; --cc-dead-bg:transparent; --cc-dead-fg:#3c4470; --cc-cur-bg:var(--a); --cc-cur-fg:#14110a; --cc-cur-ring:var(--a);
  --cc-you:var(--a); --cc-bot:var(--b); --cc-bar:var(--b); --cc-odds-fg:var(--soft); --cc-hdr:var(--soft); --cc-sw-border:var(--line); --cc-sw-on-bg:var(--ink); --cc-sw-on-fg:var(--bg); --cc-read-strong:var(--ink); }
.lp-root { height:100vh; box-sizing:border-box; display:grid; grid-template-rows:auto auto 1fr; background:var(--bg); color:var(--ink); overflow:hidden; }
button { font-family:inherit; cursor:pointer; color:inherit; }
.top { display:flex; align-items:center; gap:10px; padding:10px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
.brand { font-weight:800; font-size:20px; } .brand span { color:var(--a); }
.chip { background:var(--panel2); border:1px solid var(--line); border-radius:8px; padding:6px 11px; font-size:13px; font-weight:600; text-align:left; }
.chip small { display:block; color:var(--soft); font-size:10px; letter-spacing:.08em; text-transform:uppercase; }
.chip.b { border-color:var(--b); } .chip.on { border-color:var(--a); color:var(--a); }
.grow { flex:1; }
.seg { display:flex; border:1px solid var(--line); border-radius:8px; overflow:hidden; }
.seg button { background:var(--panel2); border:0; padding:6px 10px; font-size:12px; font-weight:600; color:var(--soft); }
.seg button.on { background:var(--ink); color:var(--bg); }
/* history bar */
.histbar { display:flex; align-items:center; gap:8px; padding:10px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
.histbar .t0 { font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--soft); font-weight:700; }
.hb { font-size:13px; font-weight:700; padding:4px 10px; border-radius:999px; }
.hb.p0 { background:rgba(245,197,66,.15); color:var(--a); } .hb.p1 { background:rgba(88,196,255,.15); color:var(--b); }
.toact { margin-left:auto; font-size:14px; font-weight:700; }
.toact.p0 { color:var(--a); } .toact.p1 { color:var(--b); }
.small { background:var(--panel2); border:1px solid var(--line); border-radius:7px; padding:4px 9px; font-size:12px; font-weight:600; }
/* main */
.main { display:grid; grid-template-columns:minmax(380px, 34vw) 1fr minmax(260px, 20vw); min-height:0; }
.col { min-height:0; overflow:auto; padding:12px 14px; }
.col + .col { border-left:1px solid var(--line); }
h3 { margin:0 0 8px; font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--soft); font-weight:700; display:flex; gap:8px; align-items:center; }
h3 .grow { flex:1; }
.note { font-size:12px; color:var(--soft); margin:4px 0 10px; line-height:1.45; }
.note b { color:var(--ink); }
/* calculator shading: fill shows probability of each claim for the player to act */
.cc.ok { background:linear-gradient(to top, var(--shade) calc(var(--sp, 0) * 100%), var(--cc-bg) 0); }
.cc .cc-o { display:none; }  /* fill height shows the probability; hover gives the number */
.cc.inhist { background:var(--a); color:#14110a; }
.lp-root[data-actor="1"] .cc.ok { --shade:rgba(88,196,255,.65); }
.lp-root[data-actor="0"] .cc.ok { --shade:rgba(245,197,66,.65); }
.callrow { display:flex; align-items:center; gap:10px; margin:8px 0 2px; font-size:13px; color:var(--soft); }
.callbar { flex:1; height:10px; border-radius:5px; background:var(--panel2); overflow:hidden; } .callbar i { display:block; height:100%; background:var(--bad); }
/* strategy table */
.tablewrap { overflow:auto; max-height:100%; border:1px solid var(--line); border-radius:10px; }
table { border-collapse:separate; border-spacing:0; font-size:12px; font-variant-numeric:tabular-nums; }
th, td { padding:0; text-align:center; }
thead th { position:sticky; top:0; background:var(--panel); z-index:2; font-weight:700; color:var(--soft); padding:6px 4px; border-bottom:1px solid var(--line); white-space:nowrap; font-family:'JetBrains Mono',monospace; }
thead th.avg { color:var(--ink); }
tbody th { position:sticky; left:0; background:var(--panel); z-index:1; text-align:left; padding:0 8px; font-family:'JetBrains Mono',monospace; font-size:13px; white-space:nowrap; cursor:pointer; border-right:1px solid var(--line); }
tbody th:hover { color:var(--a); }
tbody th small { color:var(--soft); font-family:'Inter',sans-serif; font-size:10px; margin-left:6px; }
tbody tr.focus th { color:var(--a); }
tbody tr.focus td { box-shadow:inset 0 2px 0 var(--a), inset 0 -2px 0 var(--a); }
td.p { width:46px; min-width:40px; height:24px; color:rgba(255,255,255,.9); font-weight:600; border-bottom:1px solid rgba(255,255,255,.03); }
td.p.z { color:transparent; }
td.p .d { display:block; font-size:9px; font-weight:700; }
td.tv { color:var(--soft); padding:0 6px; }
tr.avgrow th, tr.avgrow td { background:var(--panel2); font-weight:800; }
tr.rare td, tr.rare th { opacity:.38; }
/* ranges */
.rng { margin-bottom:14px; }
.rng .row { display:grid; grid-template-columns:16px 1fr 34px; gap:8px; align-items:center; font-size:12px; margin:2px 0; }
.rng .row b { font-family:'JetBrains Mono',monospace; }
.rng .row i { height:7px; border-radius:4px; background:linear-gradient(90deg, var(--c) calc(var(--v) * 100%), var(--panel2) 0); }
.rng .row em { font-style:normal; color:var(--soft); text-align:right; }
.rng.p0 { --c:var(--a); } .rng.p1 { --c:var(--b); }
.tops { display:flex; flex-wrap:wrap; gap:4px; margin-top:6px; }
.tops span { font-size:11px; padding:2px 6px; border-radius:6px; background:var(--panel2); color:var(--soft); }
.tops span b { font-family:'JetBrains Mono',monospace; color:var(--ink); margin-right:3px; }
select { background:var(--panel2); color:var(--ink); border:1px solid var(--line); border-radius:7px; padding:4px 6px; font-family:'JetBrains Mono',monospace; font-size:12px; }
.empty { color:var(--soft); padding:30px; font-size:15px; }
/* loader */
.lp-modal { position:fixed; inset:0; background:rgba(0,0,0,.6); display:flex; align-items:center; justify-content:center; z-index:50; }
.lp-modal-card { width:min(820px,92vw); max-height:84vh; display:flex; flex-direction:column; background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:16px; }
.lp-modal-head { display:flex; align-items:center; } .lp-modal-title { font-size:22px; font-weight:800; flex:1; }
.lp-x { background:none; border:0; font-size:28px; }
.lp-pathrow { display:flex; gap:8px; margin:10px 0; }
.lp-path, .lp-filter { flex:1; background:var(--panel2); border:1px solid var(--line); color:var(--ink); border-radius:8px; padding:8px 10px; font-size:13px; }
.lp-rescan { background:transparent; border:1px solid var(--line); color:inherit; border-radius:10px; padding:0 14px; font-weight:700; }
.lp-preset[hidden], .lp-group[hidden] { display:none !important; }
.lp-go { background:var(--a); color:#14110a; border:0; border-radius:8px; padding:0 18px; font-weight:800; }
.lp-err { color:var(--bad); margin-bottom:8px; }
.lp-presets { overflow-y:auto; display:flex; flex-direction:column; gap:3px; }
.lp-group { margin:10px 0 2px; font-size:11px; letter-spacing:.14em; text-transform:uppercase; color:var(--soft); font-weight:700; }
.lp-preset { display:flex; justify-content:space-between; gap:12px; text-align:left; background:var(--panel2); border:1px solid transparent; border-radius:7px; padding:7px 10px; }
.lp-preset:hover { border-color:var(--a); } .lp-preset.current { border-color:var(--b); }
.lp-preset-game { font-weight:700; font-size:13px; white-space:nowrap; } .lp-preset-rel { color:var(--soft); font-size:11px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
"""

JS = r"""
export default function (c) {
  LP.font('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');
  const d = c.data;
  const root = LP.root(c);
  const ui = LP.ui(c, {loader: false, slot: 'a', layout: LP.calcLayout('lab', 'table')});
  const send = o => LP.send(c, o);
  const P = ['P1', 'P2'];
  const heat = (p, actor) => {
    if (p <= 0.0005) return 'transparent';
    const a = 0.12 + 0.88 * Math.sqrt(p);
    return actor ? `rgba(88,196,255,${a})` : `rgba(245,197,66,${a})`;
  };

  function draw() {
    if (!d.loaded) {
      root.innerHTML = `<div class="top"><div class="brand">Policy <span>Lab</span></div></div><div></div><div class="empty">Load a policy to inspect.</div>` + LP.loaderHTML(d);
      LP.bindLoader(root, c, ui, draw, path => send({type: 'load', path, slot: 'a'})); return;
    }
    root.dataset.actor = d.actor;
    const S = d.spec;
    const inHist = new Set(d.history);
    const probOf = {};
    const src = d.focus_row || d.avg_all;
    d.claims.forEach((cl, j) => { probOf[j] = src[j + 1]; });

    // ---- calculator as history picker + action shading ----
    const view = Object.assign({}, d, {
      legal: d.terminal ? [] : d.claims.map(cl => cl.idx).filter(i => i > (d.history.length ? d.history[d.history.length - 1] : -1)),
      last_claim: d.history.length ? d.history[d.history.length - 1] : null,
      history: d.history.map((a, ply) => ({ply, who: ply % 2 === 0 ? 'you' : 'bot', idx: a})),
      hints: true, odds: d.claims.map((cl, j) => probOf[j] || 0), hint_mode: 'policy', range: null,
    });
    let calc = LP.calcFrame(view, ui.layout).replace(/<div class="calc-read">[\s\S]*?<\/div>/, `<div class="calc-read">${d.terminal ? 'Terminal position' : `Shading: how often ${P[d.actor]} makes each claim${d.focus_label ? ` holding <b>${d.focus_label}</b>` : ', averaged over its range'}`}</div>`);
    const callP = d.terminal ? 0 : src[0];

    // ---- strategy table ----
    let table = '';
    if (d.terminal) table = `<div class="note">No actions: the last claim is the highest possible.</div>`;
    else {
      const cmp = d.compare_tv != null;
      table = `<div class="tablewrap"><table><thead><tr><th style="left:0;z-index:3">${P[d.actor]} hand</th>${d.cols.map(col => `<th title="${LP.esc(col.label)}">${col.short}</th>`).join('')}${cmp ? '<th title="Total variation between the two policies at this hand">Δ</th>' : ''}</tr></thead><tbody>`;
      table += `<tr class="avgrow"><th>avg<small>over rows</small></th>${d.cols.map(col => `<td class="p" style="background:${heat(col.avg, d.actor)}">${Math.round(100 * col.avg)}${cmp ? `<span class="d">${col.avg_b != null ? Math.round(100 * col.avg_b) : ''}</span>` : ''}</td>`).join('')}${cmp ? `<td class="tv">${(100 * d.compare_tv).toFixed(0)}</td>` : ''}</tr>`;
      for (const r of d.rows) {
        table += `<tr class="${d.focus === r.i ? 'focus' : ''} ${d.rows_mode === 'range' && r.w < 0.005 ? 'rare' : ''}"><th data-hand="${r.i}" title="Click to show this hand's strategy on the buttons">${r.label}<small>${LP.pct(r.w)}</small></th>`;
        r.p.forEach((p, k) => {
          const pb = r.pb ? r.pb[k] : null;
          const diff = pb != null ? Math.round(100 * (p - pb)) : null;
          table += `<td class="p ${p < 0.005 && !(pb > 0.005) ? 'z' : ''}" style="background:${heat(p, d.actor)}" title="${LP.esc(d.cols[k].label)}: ${LP.pct(p)}${pb != null ? ' vs ' + LP.pct(pb) : ''}">${Math.round(100 * p)}${diff != null && Math.abs(diff) >= 3 ? `<span class="d" style="color:${diff > 0 ? '#fff' : '#ffb3a8'}">${diff > 0 ? '+' : ''}${diff}</span>` : ''}</td>`;
        });
        if (cmp) table += `<td class="tv">${(100 * r.tv).toFixed(0)}</td>`;
        table += '</tr>';
      }
      table += '</tbody></table></div>';
      table += `<div class="note">Rows: ${d.rows.length} of ${d.rows_total} possible hands${d.rows_mode === 'range' ? `, weighted by ${P[d.actor]}'s range` : ', weighted by deal frequency'}; percentages after each hand are those weights. Columns: CALL plus every action some shown hand plays ≥1%. ${d.compare_tv != null ? 'Small numbers: policy A minus policy B (points); Δ is the per-hand total variation.' : ''}</div>`;
    }

    // ---- ranges ----
    const rngHTML = (r, pid, title) => {
      return `<div class="rng p${pid}"><h3>${title}</h3>${r.exp.slice().reverse().map(([rk, e]) => `<div class="row"><b>${rk}</b><i style="--v:${e / S.hand_size}"></i><em>${e.toFixed(2)}</em></div>`).join('')}
        <div class="tops">${r.top.map(([h, p]) => `<span><b>${h}</b>${LP.pct(p)}</span>`).join('')}</div></div>`;
    };
    const handOpts = sel => `<option value="">—</option>` + d.hand_list.map(([i, l]) => `<option value="${i}" ${sel === i ? 'selected' : ''}>${l}</option>`).join('');

    root.innerHTML = `
      <div class="top">
        <div class="brand">Policy <span>Lab</span></div>
        <button class="chip" data-load="a"><small>Policy A · ${LP.esc(d.policy_kind)} ▾</small>${S.ranks} ranks · ${S.suits} suits · ${S.hand_size} cards · ${S.n_claims} claims</button>
        <button class="chip ${d.policy_kind_b ? 'b' : ''}" data-load="b"><small>Compare with ▾</small>${d.policy_kind_b ? LP.esc(d.path_b.split(/[\\/]/).slice(-3).join('/')) : 'none'}</button>
        ${d.policy_kind_b ? '<button class="small" data-act="unload_b">✕</button>' : ''}
        <div class="grow"></div>
        <span style="font-size:12px;color:var(--soft)">Table rows</span>
        <div class="seg"><button data-rows="range" class="${d.rows_mode === 'range' ? 'on' : ''}">By range</button><button data-rows="all" class="${d.rows_mode === 'all' ? 'on' : ''}">All hands</button></div>
      </div>
      <div class="histbar"><span class="t0">History</span>
        ${d.history.length ? d.history_labels.map((l, k) => `<span class="hb p${k % 2}">${P[k % 2]}: ${LP.esc(l)}</span>`).join('') : '<span style="color:var(--soft);font-size:13px">opening position — click claims below to add them</span>'}
        ${d.history.length ? '<button class="small" data-act="back">Undo</button><button class="small" data-act="clear">Clear</button>' : ''}
        <span class="toact p${d.actor}">${d.terminal ? 'terminal' : P[d.actor] + ' to act'}</span>
      </div>
      <div class="main">
        <div class="col">
          <h3>Claims <span class="grow"></span>${d.focus_label ? `<button class="small" data-hand="${d.focus}">✕ ${d.focus_label}</button>` : ''}</h3>
          ${calc}
          <div class="callrow">CALL<span class="callbar"><i style="width:${100 * callP}%"></i></span>${LP.pct(callP)}</div>
          <div class="note">Click a claim to add it to the history (or remove it). Gold buttons are already in the history.</div>
        </div>
        <div class="col"><h3>Strategy · ${P[d.actor]} to act</h3>${table}</div>
        <div class="col">
          <h3>Blockers</h3>
          <div class="note">Treat a hand as known (yours) when computing both ranges: <select data-blocker>${handOpts(d.blocker)}</select></div>
          ${rngHTML(d.range_actor, d.actor, `${P[d.actor]} range (to act)`)}
          ${rngHTML(d.range_other, 1 - d.actor, `${P[1 - d.actor]} range`)}
          <div class="note">Bars: expected count of each rank in that player's hand. Ranges weight each hand by how many ways it can be dealt, times the chance the policy makes that player's bids.</div>
        </div>
      </div>
      ${ui.loader ? LP.loaderHTML(d) : ''}`;

    // calculator clicks toggle history; all buttons are clickable here
    root.querySelectorAll('.cc[data-idx]').forEach(b => {
      const idx = +b.dataset.idx;
      if (inHist.has(idx)) { b.classList.add('inhist'); b.classList.remove('dead'); }
      b.style.setProperty('--sp', probOf[idx] || 0);
      b.addEventListener('click', () => send({type: 'toggle', idx}));
      b.addEventListener('mouseenter', () => { const r = root.querySelector('.calc-read'); if (r) r.innerHTML = `<b>${LP.esc(d.claims[idx].label)}</b> · ${LP.pct(probOf[idx] || 0)}`; });
    });
    root.querySelectorAll('.calc-sw [data-layout]').forEach(b => b.addEventListener('click', () => { ui.layout = b.dataset.layout; LP.setCalcLayout('lab', ui.layout); draw(); }));
    root.querySelectorAll('[data-hand]').forEach(el => el.addEventListener('click', () => send({type: 'focus', hand: +el.dataset.hand})));
    root.querySelectorAll('[data-rows]').forEach(b => b.addEventListener('click', () => send({type: 'rows', value: b.dataset.rows})));
    root.querySelectorAll('[data-act]').forEach(b => b.addEventListener('click', () => send({type: b.dataset.act})));
    root.querySelectorAll('[data-load]').forEach(b => b.addEventListener('click', () => { ui.slot = b.dataset.load; ui.loader = true; draw(); }));
    const sel = root.querySelector('[data-blocker]');
    if (sel) sel.addEventListener('change', () => send({type: 'blocker', hand: sel.value === '' ? null : +sel.value}));
    if (ui.loader) LP.bindLoader(root, c, ui, draw, path => send({type: 'load', path, slot: ui.slot}));
  }

  LP.keys(c, e => {
    const k = e.key.toLowerCase();
    if (ui.loader) { if (k === 'escape') { ui.loader = false; draw(); return true; } return false; }
    if (k === 'backspace' || k === 'u') { send({type: 'back'}); return true; }
    if (k === 'escape') { send({type: 'focus', hand: null}); return true; }
    if (k === 'g') { ui.layout = LP.nextCalcLayout(ui.layout); LP.setCalcLayout('lab', ui.layout); draw(); return true; }
    return false;
  });
  draw();
}
"""


def main() -> None:
    st.html(ab.PAGE_CSS.replace("__BG__", "#0f1220"))
    if "lab" not in st.session_state:
        lab = Lab()
        if ab.os.path.exists(ab.os.path.join(ab.DEFAULT_POLICY, "metadata.json")):
            lab.load(ab.DEFAULT_POLICY)
        st.session_state.lab = lab
    lab = st.session_state.lab
    board = ab.make_component("policy_lab", css=CSS, js=JS)

    def on_action() -> None:
        state = st.session_state.get("lab_board") or {}
        lab.apply(state.get("action") if isinstance(state, dict) else getattr(state, "action", None))

    board(key="lab_board", data=lab.payload(), on_action_change=on_action, height="content")


main()
