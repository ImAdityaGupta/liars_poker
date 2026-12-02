"""Seat-explicit matrix conversion, shared by the report and dashboard."""
ORDER=['C2','C4','G100','G50','G0','2x2_50','A011','H152']


def with_final_matches(data, matches):
    """Merge completed final-candidate cohorts, retaining original provenance."""
    pairs=[p for p in data.get('pairs',[]) if '2x2_50' not in (p['left'],p['right'])]
    for r in matches:
        if not r or not r.get('opponent'):continue
        n=r.get('n',0)
        row=dict(left='2x2_50',right=r['opponent'],completed=r.get('completed',[n,n]),
                 scored_per_seat=n,allocation='final candidate queue',source='27 November',
                 policy_identity=r.get('identity'))
        if n:
            assert r.get('scores') and all(s['n']==n for s in r['scores'])
            row.update(scores=r['scores'],balanced=r['balanced'],ci95=r['ci95'],
                       half_pp=(r['ci95'][1]-r['ci95'][0])/2)
        pairs.append(row)
    return dict(data,pairs=pairs)


def reverse(cell):
    return dict(**{k:v for k,v in cell.items() if k not in ('win','ci')},
        win=100-cell['win'],ci=None if cell['ci'] is None else [100-cell['ci'][1],100-cell['ci'][0]])


def matrices(pairs):
    balanced={};seats={}
    for p in pairs:
        if not p.get('scores'):continue
        a,b=p['left'],p['right'];extra=dict(n=p['scored_per_seat'],historical=p.get('historical',False))
        balanced[a,b]=dict(win=p['balanced'],ci=p['ci95'],**extra)
        balanced[b,a]=reverse(balanced[a,b])
        seats[a,b]=dict(win=p['scores'][0]['win_percent'],ci=p['scores'][0]['ci95'],**extra)
        # The reversed seat cell is B as P1, i.e. complement of A AS P2.
        seats[b,a]=reverse(dict(win=p['scores'][1]['win_percent'],ci=p['scores'][1]['ci95'],**extra))
    return balanced,seats


def cell(c):
    if c is None:return 'pending'
    suffix=' h' if c['historical'] else ''
    return f"{c['win']:.3f}% [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}]{suffix}"


def markdown(data):
    balanced,seats=matrices(data.get('pairs',[]));lines=[]
    lines+=['## Live matrices','',f"Updated {data['utc']}. Stage: **{data.get('status',{}).get('stage','preparing')}**.",'',
        'Cells show win % [nominal 95% CI]. `h` marks the archived A011/H152 confirmation pool. '
        'Pending cells have no completed fixed-size sample block. Self-play is not scheduled.','',
        '### 1. Balanced win rates','',
        'Row policy win rate, averaged equally across its P1 and P2 seats. Reverse cells are complements.','']
    if data.get('schedule'):
        lines+=['**Current allocation:** '+data['schedule']['note'],'']
    for number,matrix in enumerate((balanced,seats)):
        if number:
            lines+=['','### 2. Row as P1 versus column as P2','',
                '**Every cell is P1 win %.** Transposing swaps the two policies\' seats; '
                'it does not simply complement the original cell.','']
        lines+=['| Row / column | '+' | '.join(ORDER)+' |','|---|'+'---|'*len(ORDER)]
        for a in ORDER:
            lines.append('| '+a+' | '+' | '.join('—' if a==b else cell(matrix.get((a,b))) for b in ORDER)+' |')
    lines+=['','### Sample counts and precision','',
        '| Pair | Completed P1/P2 games for first policy | Scored per seat | Balanced CI half-width, pp | Allocation |',
        '|---|---:|---:|---:|---|']
    for p in data.get('pairs',[]):
        half=p.get('half_pp');width='pending' if half is None else f'{half:.3f}'
        lines.append(f"| {p['left']} / {p['right']} | {' / '.join(map(str,p['completed']))} | {p['scored_per_seat']} | {width} | {'archived' if p.get('historical') else p.get('allocation','active')} |")
    lines+=['','### G0 against its own attackers','',
        'N is the number of attacker turns forced to minimum-raise before using fresh D1 against G0. '
        'Gap = 100% minus the two defender seat win rates; this is an attacker-specific diagnostic.','',
        '| N | Scored / seat | G0 P1 win [95% CI] | G0 P2 win [95% CI] | Gap, pp [95% CI] |',
        '|---|---:|---:|---:|---:|']
    def score_cell(s):
        if not s or s.get('ci95') is None:return 'pending'
        return f"{s['win_percent']:.3f}% [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]"
    for panel in data.get('g0_attackers',[]):
        if not panel:continue
        scores=panel.get('scores',{});gap=panel.get('gap');ci=panel.get('gap_ci')
        gaptext='pending' if ci is None else f'{gap:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]'
        lines.append(f"| {panel['prefix']} | {panel['scored_per_seat']} | {score_cell(scores.get('P1'))} | {score_cell(scores.get('P2'))} | {gaptext} |")
    precision=data.get('g0_precision')
    if precision:
        scores=precision['scores'];ci=precision.get('gap_ci')
        lines+=['','Ordinary D1 with the previously validated exact-opening estimator: '
            f"P1 {score_cell(scores['P1'])}; P2 {score_cell(scores['P2'])}. "
            f"Gap {precision.get('gap')} pp; 95% CI {ci}."]
    return '\n'.join(lines)+'\n'
