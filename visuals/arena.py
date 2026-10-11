"""Liar's Poker arena — play a saved policy.

One board with three skins (Felt · Purple · Paper, switch with S) and three
claim-button layouts (Grid · Table · Rows, switch with G). Both hands sit in
the middle of the top strip, the live claim to their left and CALL to their
right. The hint button (H) cycles:

    Off → Odds → Range → Range + blockers

  Odds              chance each claim is true if the bot's cards were random
  Range             ... given the bot's bids, read through the bot's own strategy
  Range + blockers  ... and also removing the cards you hold from the bot's possible hands

Run:  streamlit run visuals/arena.py
Keys: C call · Space min-raise · N new hand · H hints · G button layout · S skin · R peek · L load
"""

import streamlit as st

st.set_page_config(page_title="Liar's Poker", layout="wide", initial_sidebar_state="collapsed")

import arena_backend as ab  # noqa: E402

CSS = r"""
/* ---------------- skins ---------------- */
.lp-root, .lp-root[data-skin="felt"] {
  --bg:radial-gradient(120% 90% at 40% 45%, #145238 0%, #0e3b2c 60%, #082419 100%);
  --ink:#f3efe3; --soft:#9fc1ae; --line:rgba(255,255,255,.12); --panel:rgba(0,0,0,.24); --you:#f5c542; --bot:#ff6f5b;
  --font-ui:'Inter',system-ui,sans-serif; --font-display:'Barlow Condensed',sans-serif; --display-weight:800; --radius:14px;
  --card-bg:#fbf8ef; --card-fg:#1d1d1d; --card-border:0; --card-shadow:0 4px 0 rgba(0,0,0,.25), 0 8px 16px rgba(0,0,0,.3);
  --card-back:repeating-linear-gradient(45deg,#8a2c22 0 7px,#a8392c 7px 14px); --card-back-border:3px solid #fbf8ef;
  --btn-bg:rgba(255,255,255,.08); --btn-fg:var(--ink); --btn-border:1px solid var(--line); --btn-on-bg:var(--ink); --btn-on-fg:#12291f;
  --call-bg:#ff6f5b; --call-fg:#fff; --call-shadow:0 5px 0 #a5382b; --call-border:0; --call-off-bg:#3d5a4d; --call-off-fg:#7f9b8d;
  --modal-bg:#10271e; --good:#2fb57a;
  --cc-bg:rgba(255,255,255,.93); --cc-fg:#14261d; --cc-border:rgba(255,255,255,.2); --cc-radius:7px; --cc-font:'Barlow Condensed',sans-serif; --cc-weight:700;
  --cc-fs:18px; --cc-h:36px; --cc-w:52px; --cc-shadow:none; --cc-hover-bg:#fff; --cc-hover-shadow:0 4px 10px rgba(0,0,0,.25);
  --cc-dead-bg:rgba(0,0,0,.18); --cc-dead-fg:rgba(255,255,255,.26); --cc-cur-bg:#08251a; --cc-cur-fg:#fff; --cc-cur-ring:var(--ink);
  --cc-you:var(--you); --cc-bot:var(--bot); --cc-bar:linear-gradient(90deg,#2fb57a,#8ee06a); --cc-odds-fg:#3b7a5c; --cc-odds-font:'Inter',sans-serif;
  --cc-hdr:var(--soft); --cc-sw-border:var(--line); --cc-sw-on-bg:var(--ink); --cc-sw-on-fg:#12291f; --cc-read-strong:var(--ink);
}
.lp-root[data-skin="purple"] {
  --bg:radial-gradient(90% 70% at 50% 35%, #3a2280 0%, #2b1760 45%, #170d33 100%);
  --ink:#f4f1ff; --soft:#a99ed0; --line:rgba(255,255,255,.14); --panel:rgba(255,255,255,.05); --you:#c6f432; --bot:#ff4f8b;
  --font-ui:'Outfit','Inter',sans-serif; --font-display:'Outfit',sans-serif; --display-weight:800; --radius:22px;
  --card-bg:#fffdf6; --card-fg:#1d1633; --card-border:0; --card-shadow:0 6px 16px rgba(0,0,0,.35);
  --card-back:linear-gradient(135deg,#ff4f8b,#7b3cff); --card-back-border:3px solid #fffdf6;
  --btn-bg:rgba(255,255,255,.07); --btn-fg:var(--ink); --btn-border:1px solid var(--line); --btn-on-bg:var(--ink); --btn-on-fg:#170d33;
  --call-bg:#ff4f8b; --call-fg:#fff; --call-shadow:0 6px 0 #b3285c; --call-border:0; --call-off-bg:rgba(255,255,255,.08); --call-off-fg:rgba(255,255,255,.3);
  --modal-bg:#231451; --good:#29c27a;
  --cc-bg:#fffdf6; --cc-fg:#1d1633; --cc-border:transparent; --cc-radius:11px; --cc-font:'Outfit',sans-serif; --cc-weight:800;
  --cc-fs:18px; --cc-h:38px; --cc-w:54px; --cc-shadow:0 4px 0 #bcb3dd; --cc-hover-bg:#fff; --cc-hover-shadow:0 6px 0 #bcb3dd;
  --cc-dead-bg:rgba(255,255,255,.06); --cc-dead-fg:rgba(255,255,255,.24); --cc-cur-bg:#ff4f8b; --cc-cur-fg:#fff; --cc-cur-ring:#fff;
  --cc-bar:#29c27a; --cc-odds-fg:#8a80b5; --cc-odds-font:'Outfit',sans-serif; --cc-sw-on-fg:#170d33;
}
.lp-root[data-skin="paper"] {
  --bg:#f3ede2;
  --ink:#1d1a16; --soft:#6f665a; --line:#d6cbb8; --panel:#e9e1d2; --you:#1f5fbf; --bot:#c8412b;
  --font-ui:'Instrument Sans','Inter',sans-serif; --font-display:'Fraunces',Georgia,serif; --display-weight:800; --radius:14px;
  --card-bg:#fffdf8; --card-fg:#1d1a16; --card-border:1.5px solid #1d1a16; --card-shadow:3px 3px 0 #1d1a16;
  --card-back:repeating-linear-gradient(-45deg,#c8412b 0 5px,#e7765f 5px 10px); --card-back-border:1.5px solid #1d1a16;
  --btn-bg:#fffdf8; --btn-fg:var(--ink); --btn-border:1px solid var(--line); --btn-on-bg:var(--ink); --btn-on-fg:#f3ede2;
  --call-bg:#c8412b; --call-fg:#fff; --call-shadow:4px 4px 0 #1d1a16; --call-border:2px solid #1d1a16; --call-off-bg:#e3dacb; --call-off-fg:#a59a88;
  --modal-bg:#f3ede2; --good:#b8862b;
  --cc-bg:#fffdf8; --cc-fg:#1d1a16; --cc-border:#1d1a16; --cc-radius:8px; --cc-font:'Fraunces',Georgia,serif; --cc-weight:700;
  --cc-fs:18px; --cc-h:36px; --cc-w:50px; --cc-shadow:3px 3px 0 #1d1a16; --cc-hover-bg:#fff6dc; --cc-hover-shadow:4px 4px 0 #1d1a16;
  --cc-dead-bg:transparent; --cc-dead-fg:#b9ad99; --cc-cur-bg:#1d1a16; --cc-cur-fg:#f3ede2; --cc-cur-ring:#1d1a16;
  --cc-bar:#b8862b; --cc-odds-fg:#6f665a; --cc-odds-font:'Instrument Sans',sans-serif; --cc-sw-on-fg:#f3ede2;
}
.lp-root[data-skin="paper"] .cc.dead:not(.cur) { border:1px dashed var(--line); }
.lp-root[data-skin="paper"] .cc.cur { box-shadow:3px 3px 0 var(--bot); }
.lp-root[data-skin="paper"] .call:not(:disabled), .lp-root[data-skin="paper"] .minr { box-shadow:var(--call-shadow); }
.lp-root[data-skin="paper"] .minr { border:2px solid var(--ink); }

/* ---------------- layout ---------------- */
.lp-root { height:100vh; box-sizing:border-box; display:grid; grid-template-rows:auto auto 1fr; overflow:hidden;
  background:var(--bg); color:var(--ink); font-family:var(--font-ui); }
button { font-family:inherit; cursor:pointer; color:inherit; }
.top { display:flex; align-items:center; gap:8px; padding:9px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
.brand { font-family:var(--font-display); font-weight:var(--display-weight); font-size:25px; letter-spacing:.02em; margin-right:4px; white-space:nowrap; }
.brand span { color:var(--bot); }
.lp-root[data-skin="felt"] .brand { text-transform:uppercase; letter-spacing:.06em; } .lp-root[data-skin="felt"] .brand span { color:var(--you); }
.opp { display:flex; flex-direction:column; line-height:1.15; padding:4px 12px; border-radius:10px; background:var(--btn-bg); border:var(--btn-border); text-align:left; }
.opp small { color:var(--soft); font-size:11px; } .opp b { font-size:14px; }
.spacer { flex:1; }
.score { display:flex; align-items:baseline; gap:8px; font-family:var(--font-display); font-weight:var(--display-weight); font-size:28px; }
.score .lbl { font-family:var(--font-ui); font-size:11px; letter-spacing:.12em; color:var(--soft); font-weight:600; }
.score .y { color:var(--you); } .score .b { color:var(--bot); }
.seg { display:flex; border:var(--btn-border); border-radius:10px; overflow:hidden; }
.seg button { background:var(--btn-bg); border:0; padding:7px 10px; font-size:13px; font-weight:600; color:var(--soft); }
.seg button.on { background:var(--btn-on-bg); color:var(--btn-on-fg); }
.tbtn { background:var(--btn-bg); border:var(--btn-border); border-radius:10px; padding:7px 10px; font-size:13px; font-weight:600; white-space:nowrap; }
.tbtn.on { border-color:var(--you); color:var(--you); }
.tbtn kbd { font-family:inherit; font-size:11px; opacity:.55; margin-left:4px; }
.tbtn b { font-weight:800; }

/* strip: claim · hands (centred) · actions */
.strip { display:grid; grid-template-columns:1fr auto 1fr; gap:24px; align-items:center; margin:12px 16px 0; padding:12px 20px; border-radius:var(--radius); background:var(--panel); border:1px solid var(--line); }
.claimbox { justify-self:start; min-width:0; }
.claimbox small { display:block; font-size:11px; letter-spacing:.16em; text-transform:uppercase; color:var(--soft); font-weight:700; }
.claimbox .name { font-family:var(--font-display); font-weight:var(--display-weight); font-size:clamp(24px,2.6vw,36px); line-height:1.05; margin:2px 0 6px; }
.claimbox .name.by-you { color:var(--you); } .claimbox .name.by-bot { color:var(--bot); }
.claimbox .name.fresh { animation:claimIn .3s ease-out .25s backwards; }
@keyframes claimIn { from { opacity:0; transform:translateY(6px); } }
.promise { display:flex; gap:4px; margin-bottom:4px; }
.pc { width:22px; height:30px; border-radius:5px; display:flex; align-items:center; justify-content:center; font-family:var(--font-display); font-weight:800; font-size:15px; background:var(--card-bg); color:var(--card-fg); }
.pc.mine { box-shadow:0 0 0 2px var(--you); }
.pc.unk { background:transparent; color:var(--soft); border:1.5px dashed var(--soft); box-sizing:border-box; }
.claimbox .odds { font-size:13px; color:var(--soft); } .claimbox .odds b { color:var(--ink); }
.hands { display:flex; gap:22px; align-items:flex-end; justify-self:center; }
.seat .who { font-size:11px; letter-spacing:.16em; text-transform:uppercase; color:var(--soft); font-weight:700; margin-bottom:6px; display:flex; gap:8px; align-items:center; white-space:nowrap; }
.seat.you .who { color:var(--you); } .seat.bot .who { color:var(--bot); }
.cards { display:flex; gap:7px; }
.card { width:clamp(42px,3.8vw,64px); aspect-ratio:5/7; border-radius:9px; background:var(--card-bg); color:var(--card-fg); border:var(--card-border); box-sizing:border-box;
  display:flex; align-items:center; justify-content:center; position:relative; font-family:var(--font-display); font-weight:800; font-size:clamp(26px,2.6vw,44px); box-shadow:var(--card-shadow); }
.card .c { position:absolute; top:3px; left:6px; font-size:.34em; }
.card.back { background:var(--card-back); border:var(--card-back-border); }
.card.hit { outline:3px solid var(--you); outline-offset:1px; }
.vs { align-self:center; font-weight:800; color:var(--soft); font-size:12px; letter-spacing:.14em; padding-top:16px; }
.status { font-size:11px; letter-spacing:.04em; text-transform:none; font-weight:600; color:var(--soft); }
.status.turn { color:var(--you); }
.dots i { display:inline-block; width:6px; height:6px; margin:0 1px; border-radius:50%; background:var(--bot); animation:blink 1s infinite; }
.dots i:nth-child(2){animation-delay:.2s} .dots i:nth-child(3){animation-delay:.4s}
@keyframes blink { 0%,100%{opacity:.2} 50%{opacity:1} }
.acts { justify-self:end; display:flex; gap:10px; align-items:stretch; }
.minr { background:var(--btn-bg); border:var(--btn-border); border-radius:12px; padding:6px 14px; text-align:left; font-size:15px; font-weight:700; }
.minr small { display:block; font-size:10px; letter-spacing:.14em; color:var(--soft); font-weight:600; }
.minr:disabled { opacity:.35; cursor:default; }
.call { background:var(--call-bg); color:var(--call-fg); border:var(--call-border); border-radius:12px; padding:10px 28px; font-family:var(--font-display); font-size:30px; font-weight:800; letter-spacing:.06em; box-shadow:var(--call-shadow); }
.call small { font-family:var(--font-ui); font-size:12px; opacity:.6; margin-left:6px; letter-spacing:0; }
.call:disabled { background:var(--call-off-bg); color:var(--call-off-fg); box-shadow:none; cursor:default; }
.call:not(:disabled):hover { filter:brightness(1.07); }

/* main */
.main { display:grid; grid-template-columns:1fr minmax(240px, 21vw); min-height:0; }
.work { padding:14px 18px 16px; min-height:0; display:flex; flex-direction:column; }
.work .calc-frame { flex:1; }
.side { margin:12px 16px 16px 0; border-radius:var(--radius); background:var(--panel); border:1px solid var(--line); display:flex; flex-direction:column; min-height:0; overflow:hidden; }
.sec { padding:12px 14px; border-bottom:1px solid var(--line); }
.sec h3 { margin:0 0 8px; font-size:11px; letter-spacing:.16em; text-transform:uppercase; color:var(--soft); font-weight:700; }
.rng-row { display:grid; grid-template-columns:16px 1fr 34px; gap:8px; align-items:center; font-size:13px; padding:1px 0; }
.rng-row b { font-family:var(--font-display); font-size:15px; }
.rng-row i { height:7px; border-radius:4px; background:linear-gradient(90deg,var(--bot) calc(var(--v) * 100%), var(--line) 0); }
.rng-row em { font-style:normal; text-align:right; color:var(--soft); font-variant-numeric:tabular-nums; }
.rng-top { display:flex; flex-wrap:wrap; gap:5px; margin-top:8px; }
.rng-top span { font-size:12px; padding:2px 7px; border-radius:7px; border:1px solid var(--line); color:var(--soft); }
.rng-top span b { font-family:var(--font-display); color:var(--ink); font-size:14px; margin-right:4px; }
.hist { flex:1; overflow-y:auto; padding:10px 12px; display:flex; flex-direction:column; gap:5px; }
.h { display:grid; grid-template-columns:20px 1fr; align-items:center; gap:6px; padding:6px 10px; border-radius:10px; background:var(--btn-bg); }
.h .n { font-size:11px; color:var(--soft); font-weight:700; }
.h .t { font-size:clamp(14px,1.1vw,18px); font-weight:700; }
.h .w { font-size:10px; font-weight:800; letter-spacing:.14em; text-transform:uppercase; }
.h.you { border-left:4px solid var(--you); } .h.you .w { color:var(--you); }
.h.bot { border-left:4px solid var(--bot); } .h.bot .w { color:var(--bot); }
.h.fresh { animation:pop .3s ease-out; } .h.bot.fresh { animation:pop .3s ease-out .25s backwards; }
@keyframes pop { from { transform:translateX(20px); opacity:0 } to { transform:none; opacity:1 } }
.hist .none { color:var(--soft); font-size:14px; padding:4px; }
.hold { padding:0 14px 12px; font-size:12px; color:var(--soft); }
.lp-pending .cc, .lp-pending .call, .lp-pending .minr { pointer-events:none; }

/* result */
.result { display:flex; flex-direction:column; gap:12px; justify-content:center; align-items:center; text-align:center; border-radius:var(--radius); background:var(--panel); border:1px solid var(--line); padding:18px; flex:1; min-height:0; overflow:auto; }
.result .big { font-family:var(--font-display); font-size:58px; font-weight:800; line-height:1; }
.result .big.you { color:var(--you); } .result .big.bot { color:var(--bot); }
.result .why { font-size:18px; max-width:760px; }
.counts { display:flex; gap:8px; flex-wrap:wrap; justify-content:center; }
.cnt { width:56px; padding:6px 0; border-radius:10px; background:var(--btn-bg); border:1px solid var(--line); font-family:var(--font-display); }
.cnt b { display:block; font-size:26px; } .cnt small { display:block; font-size:11px; color:var(--soft); font-family:var(--font-ui); }
.cnt.need { outline:2px solid var(--you); }
.again { background:var(--you); color:#14110a; border:0; border-radius:12px; padding:11px 26px; font-size:19px; font-weight:800; }
.lp-root[data-skin="paper"] .again { color:#fff; }
.lp-review { display:flex; gap:12px; flex-wrap:wrap; justify-content:center; }
.lp-review-move { background:var(--btn-bg); border:1px solid var(--line); border-radius:12px; padding:10px 12px; min-width:230px; text-align:left; }
.lp-review-head { font-size:13px; color:var(--soft); margin-bottom:6px; } .lp-review-head b { color:var(--ink); }
.lp-review-row { display:grid; grid-template-columns:1fr 70px 40px; gap:8px; align-items:center; font-size:13px; padding:2px 0; }
.lp-review-row i { height:6px; border-radius:3px; background:linear-gradient(90deg,var(--bot) calc(var(--p)*100%), var(--line) 0); }
.lp-review-row em { font-style:normal; text-align:right; color:var(--soft); }
.lp-review-row.chosen span { color:var(--bot); font-weight:800; }

/* loader */
.lp-modal { position:fixed; inset:0; background:rgba(0,0,0,.55); display:flex; align-items:center; justify-content:center; z-index:50; }
.lp-modal-card { width:min(820px,92vw); max-height:84vh; display:flex; flex-direction:column; background:var(--modal-bg); border:1px solid var(--line); border-radius:18px; padding:18px; box-shadow:0 30px 80px rgba(0,0,0,.5); }
.lp-modal-head { display:flex; align-items:center; } .lp-modal-title { font-family:var(--font-display); font-size:28px; font-weight:800; flex:1; }
.lp-x { background:none; border:0; font-size:30px; }
.lp-pathrow { display:flex; gap:8px; margin:10px 0; }
.lp-path, .lp-filter { flex:1; background:var(--btn-bg); border:var(--btn-border); color:var(--ink); border-radius:10px; padding:10px 12px; font-size:14px; }
.lp-rescan { background:transparent; border:1px solid var(--line); color:inherit; border-radius:10px; padding:0 14px; font-weight:700; }
.lp-preset[hidden], .lp-group[hidden] { display:none !important; }
.lp-go { background:var(--you); color:#14110a; border:0; border-radius:10px; padding:0 20px; font-weight:800; }
.lp-err { color:var(--bot); margin-bottom:8px; }
.lp-presets { overflow-y:auto; display:flex; flex-direction:column; gap:4px; }
.lp-group { margin:10px 0 2px; font-size:12px; letter-spacing:.16em; text-transform:uppercase; color:var(--soft); font-weight:700; }
.lp-preset { display:flex; justify-content:space-between; gap:12px; text-align:left; background:var(--btn-bg); border:1px solid transparent; border-radius:8px; padding:8px 10px; }
.lp-preset:hover { border-color:var(--you); } .lp-preset.current { border-color:var(--bot); }
.lp-preset-game { font-weight:700; font-size:14px; white-space:nowrap; } .lp-preset-rel { color:var(--soft); font-size:12px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.welcome { display:flex; align-items:center; justify-content:center; font-size:22px; color:var(--soft); }

/* other screen shapes */
@media (orientation: portrait), (max-width: 1150px) {
  .top .spacer { display:none; } .top .score { margin-left:auto; }
  .strip { grid-template-columns:1fr auto; gap:14px 18px; margin:10px 12px 0; }
  .hands { grid-column:1 / -1; grid-row:1; }
  .main { grid-template-columns:1fr 220px; }
}
@media (orientation: portrait) {
  .main { grid-template-columns:1fr; grid-template-rows:1fr auto; }
  .work { padding:12px; }
  .side { margin:0 12px 12px; height:min(26vh, 300px); }
}
@media (min-width: 2200px) and (min-height: 1250px) { .lp-root { zoom:1.35; height:calc(100vh / 1.35); } }
@media (min-width: 3200px) and (min-height: 1800px) { .lp-root { zoom:1.8; height:calc(100vh / 1.8); } }
"""

JS = r"""
export default function (c) {
  LP.font('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@600;700;800&family=Inter:wght@400;600;700;800&family=Outfit:wght@400;600;700;800;900&family=Fraunces:opsz,wght@9..144,400;9..144,700;9..144,800&family=Instrument+Sans:wght@400;600;700&display=swap');
  let d = c.data;
  const root = LP.root(c);
  const SKINS = [['felt', 'Felt'], ['purple', 'Purple'], ['paper', 'Paper']];
  const ui = LP.ui(c, {loader: false, lastPly: -1, lastHand: -1, layout: LP.calcLayout('arena', 'grid'), skin: savedSkin()});
  const send = o => LP.send(c, o);
  const words = ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight'];

  function savedSkin() { try { const v = localStorage.getItem('lp-skin'); return SKINS.some(s => s[0] === v) ? v : 'felt'; } catch (e) { return 'felt'; } }
  function setSkin(v) { ui.skin = v; try { localStorage.setItem('lp-skin', v); } catch (e) {} draw(); }
  function setLayout(v) { ui.layout = v; LP.setCalcLayout('arena', v); draw(); }
  const card = (cd, cls = '') => `<div class="card ${cls}"><span class="c">${cd.rank}${cd.suit == null ? '' : '♠♥♦♣'[cd.suit]}</span>${cd.rank}</div>`;

  function bid(idx) {
    if (d.turn !== 'you' || !d.legal.includes(idx)) return;
    d = LP.optimistic(d, idx);
    draw();
    send({type: 'claim', idx});
  }

  function draw() {
    root.dataset.skin = ui.skin;
    if (!d.loaded) {
      root.innerHTML = `<div class="top"><div class="brand">Liar's <span>Poker</span></div></div><div></div><div class="welcome">Load an opponent to begin.</div>` + LP.loaderHTML(d);
      LP.bindLoader(root, c, ui, draw); return;
    }
    const S = d.spec;
    const mine = Object.fromEntries(d.mine);
    const last = LP.claimOf(d, d.last_claim);
    const lastBy = d.history.filter(h => h.idx >= 0).slice(-1)[0];
    const need = last ? new Set(last.need.map(x => x[0])) : new Set();
    const fresh = h => !(ui.lastHand === d.hand_no && h.ply <= ui.lastPly);

    // ---- strip: claim (left) ----
    let claimbox;
    if (last) {
      let prom = '';
      for (const [r, n] of last.need) {
        const have = Math.min(mine[r] || 0, n);
        for (let j = 0; j < n; j++) prom += j < have ? `<div class="pc mine">${r}</div>` : `<div class="pc unk">${r}</div>`;
      }
      claimbox = `<small>${lastBy.who === 'you' ? 'Your claim' : 'Bot claims'}</small>
        <div class="name by-${lastBy.who} ${lastBy.who === 'bot' && fresh(lastBy) ? 'fresh' : ''}">${LP.esc(last.label)}</div>
        <div class="promise" title="Outlined: cards you hold. Dashed: must be in the other hand">${prom}</div>
        ${d.hints && d.turn !== 'over' ? `<div class="odds">${d.hint_label}: true <b>${LP.pct(d.odds[last.idx])}</b> ${LP.hintWhy(d)}</div>` : ''}`;
    } else {
      claimbox = `<small>No claim yet</small><div class="name">${d.turn === 'you' ? 'You open' : 'Bot opens…'}</div>`;
    }

    // ---- strip: hands (centre) ----
    const status = d.turn === 'bot' ? `<span class="status">thinking <span class="dots"><i></i><i></i><i></i></span></span>`
      : d.turn === 'you' ? `<span class="status turn">your move</span>` : '';
    const botCards = d.bot_hand ? d.bot_hand.map(x => card(x, need.has(x.rank) ? 'hit' : '')).join('') : Array(d.bot_cards).fill('<div class="card back"></div>').join('');
    const min = d.turn === 'you' && d.legal.length ? d.claims[d.legal[0]] : null;

    // ---- work: calculator or result ----
    let work;
    if (d.turn === 'over') {
      const R = d.result;
      const why = R.caller === 'you'
        ? `You called the bot's <b>${LP.esc(R.claim)}</b> — it was <b>${R.was_true ? 'true' : 'a bluff'}</b>.`
        : `The bot called your <b>${LP.esc(R.claim)}</b> — it was <b>${R.was_true ? 'true' : 'false'}</b>.`;
      let counts = '<div class="counts">';
      for (const [r, n] of R.counts) {
        const nd = R.need.find(x => x[0] === r);
        counts += `<div class="cnt ${nd ? 'need' : ''}"><small>${r}s</small><b>${n}</b><small>${nd ? 'need ' + nd[1] : '&nbsp;'}</small></div>`;
      }
      work = `<div class="result"><div class="big ${R.winner}">${R.winner === 'you' ? 'You win' : 'Bot wins'}</div>
        <div class="why">${why}</div>${counts}</div><div style="color:var(--soft);font-size:13px">Cards of each rank across both hands</div>
        <button class="again" data-act="new">Deal again · N</button>${LP.reviewHTML(d)}</div>`;
    } else {
      work = LP.calcFrame(d, ui.layout);
    }

    // ---- side: bot range + bidding log ----
    let rangeSec = '';
    if (d.range) {
      const mx = Math.max(S.suits, ...d.range.exp.map(x => x[1]));
      rangeSec = `<div class="sec"><h3>Bot's range · ${d.hint_label.toLowerCase()}</h3>
        ${d.range.exp.slice().reverse().map(([r, e]) => `<div class="rng-row"><b>${r}</b><i style="--v:${e / S.hand_size}"></i><em>${e.toFixed(1)}</em></div>`).join('')}
        <div class="rng-top">${d.range.top.map(([h, p]) => `<span><b>${h}</b>${LP.pct(p)}</span>`).join('')}</div></div>`;
    }
    let hist = d.history.length ? '' : `<div class="none">No bids yet.</div>`;
    for (const h of d.history) {
      hist += `<div class="h ${h.who}${fresh(h) ? ' fresh' : ''}"><div class="n">${h.ply + 1}</div><div><div class="w">${h.who === 'you' ? 'You' : 'Bot'}</div><div class="t">${LP.esc(h.label)}</div></div></div>`;
    }
    const hold = d.mine.filter(x => x[1]).reverse().map(x => x[1] === 1 ? `one ${x[0]}` : `${words[x[1]] || x[1]} ${x[0]}s`).join(', ');
    const seatNow = d.pending_seat || (d.you_open ? 'first' : 'second');

    root.innerHTML = `
      <div class="top">
        <div class="brand">Liar's <span>Poker</span></div>
        <button class="opp" data-act="loader"><small>Opponent · ${LP.esc(d.policy_kind)} ▾</small><b>${S.ranks} ranks · ${S.suits} suits · ${S.hand_size} cards · ${S.n_claims} claims</b></button>
        <div class="spacer"></div>
        <div class="score"><span class="lbl">YOU</span><span class="y">${d.score.you}</span><span style="opacity:.4">–</span><span class="b">${d.score.bot}</span><span class="lbl">BOT</span></div>
        <div class="spacer"></div>
        <div class="seg" title="Who opens the bidding${d.pending_seat ? ' (applies next hand)' : ''}"><button data-seat="first" class="${seatNow === 'first' ? 'on' : ''}">You open</button><button data-seat="second" class="${seatNow === 'second' ? 'on' : ''}">Bot opens</button></div>
        <button class="tbtn ${d.hints ? 'on' : ''}" data-act="hints" title="Off → Odds → Range → Range|Blockers">Hints <b>${d.hint_label}</b><kbd>H</kbd></button>
        <button class="tbtn ${d.reveal ? 'on' : ''}" data-act="reveal">Peek<kbd>R</kbd></button>
        <button class="tbtn" data-act="new">New hand<kbd>N</kbd></button>
        <button class="tbtn" data-act="reset_score" title="Reset score">Reset</button>
        <div class="seg" title="Skin (S)">${SKINS.map(([v, n]) => `<button data-skin="${v}" class="${ui.skin === v ? 'on' : ''}">${n}</button>`).join('')}</div>
      </div>
      <div class="strip">
        <div class="claimbox">${claimbox}</div>
        <div class="hands">
          <div class="seat you"><div class="who">You</div><div class="cards">${d.hand.map(x => card(x, need.has(x.rank) ? 'hit' : '')).join('')}</div></div>
          <div class="vs">VS</div>
          <div class="seat bot"><div class="who">Bot ${status}</div><div class="cards">${botCards}</div></div>
        </div>
        <div class="acts">
          <button class="minr" data-act="minraise" ${min ? '' : 'disabled'}><small>MIN RAISE · SPACE</small>${min ? LP.esc(min.label) : '—'}</button>
          <button class="call" data-act="call" ${d.can_call ? '' : 'disabled'}>CALL<small>C</small></button>
        </div>
      </div>
      <div class="main">
        <div class="work">${work}</div>
        <div class="side">${rangeSec}<div class="hist">${hist}</div><div class="hold">Hand ${d.hand_no}. You hold ${hold}; the deck has ${S.suits} of each rank.</div></div>
      </div>
      ${ui.loader ? LP.loaderHTML(d) : ''}`;

    if (d.turn !== 'over') { LP.bindCalc(root, d, bid, setLayout); LP.autoFit(c, root, 1.5); }
    root.querySelectorAll('[data-act]').forEach(b => b.addEventListener('click', () => act(b.dataset.act)));
    root.querySelectorAll('[data-seat]').forEach(b => b.addEventListener('click', () => send({type: 'seat', value: b.dataset.seat})));
    root.querySelectorAll('[data-skin]').forEach(b => { if (b.tagName === 'BUTTON') b.addEventListener('click', () => setSkin(b.dataset.skin)); });
    if (ui.loader) LP.bindLoader(root, c, ui, draw);
    const hs = root.querySelector('.hist'); if (hs) hs.scrollTop = hs.scrollHeight;
    ui.lastPly = d.history.length - 1; ui.lastHand = d.hand_no;
  }

  function act(a) {
    if (a === 'loader') { ui.loader = true; draw(); return; }
    if (a === 'minraise') { if (d.turn === 'you' && d.legal.length) bid(d.legal[0]); return; }
    send({type: a});
  }

  LP.keys(c, e => {
    const k = e.key.toLowerCase();
    if (!d.loaded || ui.loader) { if (k === 'escape') { ui.loader = false; draw(); return true; } return false; }
    if (k === 'c') { if (d.can_call) act('call'); return true; }
    if (k === ' ') { act('minraise'); return true; }
    if (k === 'n' || (k === 'enter' && d.turn === 'over')) { act('new'); return true; }
    if (k === 'h') { act('hints'); return true; }
    if (k === 'g') { setLayout(LP.nextCalcLayout(ui.layout)); return true; }
    if (k === 's') { const i = SKINS.findIndex(s => s[0] === ui.skin); setSkin(SKINS[(i + 1) % SKINS.length][0]); return true; }
    if (k === 'r') { act('reveal'); return true; }
    if (k === 'l') { act('loader'); return true; }
    return false;
  });
  draw();
}
"""

board = ab.make_component("arena_main", css=CSS, js=JS)
ab.run(board, key="arena_board", background="#0e3b2c")
