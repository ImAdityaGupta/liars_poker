"""Compact final report and recoverable policy inventory; no extra big copy."""
from scripts.pbs_continuation_study import OUT,read,atomic,sha
from scripts.pbs_final_study import FINAL,recipe

def run():
    selection=read(FINAL/'selection.json');receipt=read(FINAL/'opening/complete.json')
    attacks={str(n):read(FINAL/f'n{n}/result.json') for n in (0,1,2)}
    precision=read(FINAL/'precision/result.json');matches={n:read(FINAL/f'matches/{n}/result.json') for n in ('G50','H152','G100','G0','A011')}
    model=OUT/f"fit512/{selection['arm']}/model.pt"
    inventory=dict(matrix=dict(path=str(model),sha256=sha(model)),opening=dict(path=str(FINAL/'opening'),receipt=receipt),
        selection=selection,recipe=recipe(),attacks=attacks,precision=precision,matches=matches)
    atomic(FINAL/'report.json',inventory)
    def fmt(v):
        if not v:return 'Pending'
        ci=v.get('ci95');return f"{v['win_percent']:.3f}%"+(f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else '')
    lines=['# Final 5v5 six-rank continuation candidate','',f"Selected architecture: **{selection['arm']}**. {selection['reason']}.",
        '', 'Uniform four-ply + 2,097,152 extra edges, 16 growth stages, 8,192 final CFR+ updates. Later: 65,536 extra edges / 1,024 updates. G50 gadget; commit to frontier.',
        '', '| Attack | P1 win rate [95% CI] | P2 win rate [95% CI] | Gap (pp) |','|---|---|---|---|']
    for n,row in attacks.items():
        if n=='0' and precision and all(precision.get('scores',{}).values()):row=precision
        lines.append(f"| N{n} | {fmt(row.get('scores',{}).get('P1'))} | {fmt(row.get('scores',{}).get('P2'))} | {row.get('gap')} |")
    lines+=['','## Frozen-policy matches','','| Opponent | Balanced win rate [95% CI] | Games per seat |','|---|---|---|']
    for name,row in matches.items():lines.append(f"| {name} | {row.get('balanced')} {row.get('ci95')} | {row.get('n')} |")
    lines+=['','These are attacker and fixed-match diagnostics, not certified equilibrium exploitability. Architecture-selection scores are exploratory; final-policy scores use a separate seed stream.',
        '',f"Policy inventory: `{FINAL/'report.json'}`. The opening arrays are already losslessly compressed and hash-verified."]
    (FINAL/'report.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':run()
