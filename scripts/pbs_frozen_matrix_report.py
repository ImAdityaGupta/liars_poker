"""Seat-explicit matrix conversion, shared by the report and dashboard."""
ORDER=['C2','C4','G100','G50','A011','H152']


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
    for number,matrix in enumerate((balanced,seats)):
        if number:
            lines+=['','### 2. Row as P1 versus column as P2','',
                '**Every cell is P1 win %.** Transposing swaps the two policies\' seats; '
                'it does not simply complement the original cell.','']
        lines+=['| Row / column | '+' | '.join(ORDER)+' |','|---|'+'---|'*len(ORDER)]
        for a in ORDER:
            lines.append('| '+a+' | '+' | '.join('—' if a==b else cell(matrix.get((a,b))) for b in ORDER)+' |')
    lines+=['','### Sample counts and precision','',
        '| Pair | Completed P1/P2 games for first policy | Scored per seat | Balanced CI half-width, pp | Precision target reached |',
        '|---|---:|---:|---:|---|']
    for p in data.get('pairs',[]):
        half=p.get('half_pp');width='pending' if half is None else f'{half:.3f}'
        lines.append(f"| {p['left']} / {p['right']} | {' / '.join(map(str,p['completed']))} | {p['scored_per_seat']} | {width} | {'archived' if p.get('historical') else 'yes' if p.get('precision_met') else 'no'} |")
    return '\n'.join(lines)+'\n'
