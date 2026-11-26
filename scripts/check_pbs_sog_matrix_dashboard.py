"""Live browser check: scores, zoom, axis selection and narrow-screen layout."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

OUT=Path('artifacts/pbs_sog_matrix_dashboard_check');OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1360,'height':1024})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18813',wait_until='domcontentloaded',timeout=60000)
    page.wait_for_function("document.getElementById('gap').data?.[0]?.x.length >= 4",timeout=60000)
    data=page.evaluate("fetch('/api/state').then(r=>r.json())")
    assert data['process']=='running' or data.get('study',{}).get('active'),data['process']
    assert data['panels'][-1]['cycle']>=3
    assert len(data['controls'])==2
    assert page.locator('.js-plotly-plot').count()==4
    assert '2.06' in page.locator('#scores').inner_text()
    assert not page.locator('#error').inner_text()
    for candidate in ('projected64k','projected256k','nov10_exact'):
        assert page.locator(f'#study-scores tr[data-candidate="{candidate}"]').count()==1
    # Exercise a missing second seat and then an arriving score in the actual
    # renderer, even if the live job finishes while this browser check runs.
    page.evaluate("""() => {
        const fixture=structuredClone(data);
        let row=fixture.study.results.find(r=>r.name==='nov10_exact');
        row.scores={P1:{n:4,win_percent:47.25,ci95:[45,49.5]},P2:null};
        row.gap=null;row.gap_ci=null;row.running=true;row.provisional=true;
        row.state='Scoring · provisional';row.target_per_seat=128;
        render(fixture);
    }""")
    row=page.locator('#study-scores tr[data-candidate="nov10_exact"]')
    assert '4 / 0' in row.inner_text() and 'Pending both seats' in row.inner_text()
    page.evaluate("""() => {
        const fixture=structuredClone(data);
        let row=fixture.study.results.find(r=>r.name==='nov10_exact');
        row.scores.P2={n:2,win_percent:49,ci95:[47,51]};row.gap=3.75;row.gap_ci=[1,6.5];
        render(fixture);
    }""")
    assert '4 / 2' in row.inner_text() and '3.75 pp' in row.inner_text()
    page.evaluate('refresh()');page.wait_for_function('!busy')
    box=page.locator('#gap .nsewdrag').bounding_box()
    before=page.locator('#gap').evaluate('e=>e._fullLayout.xaxis.range')
    page.mouse.move(box['x']+box['width']*.15,box['y']+box['height']*.2)
    page.mouse.down()
    page.mouse.move(box['x']+box['width']*.75,box['y']+box['height']*.8,steps=10)
    page.mouse.up()
    page.wait_for_function("document.getElementById('gap')._fullLayout.xaxis.autorange === false")
    after=page.locator('#gap').evaluate('e=>e._fullLayout.xaxis.range')
    assert after!=before,(before,after)
    page.evaluate('refresh()')
    page.wait_for_function('!busy')
    assert page.locator('#gap').evaluate('e=>e._fullLayout.xaxis.range')==after
    page.locator('#reset').click()
    page.locator('#xmode').select_option('label_total')
    page.wait_for_function("document.getElementById('gap')._fullLayout.xaxis.title.text.includes('labels')")
    page.locator('#xmode').select_option('cycle')
    page.locator('#legacy').uncheck()
    expected=sum(not r['legacy'] for r in data['panels'])
    page.wait_for_function("n=>document.getElementById('gap').data[0].x.length === n",arg=expected)
    page.locator('#legacy').check()
    ticks=page.locator('#gap .xtick text').all_text_contents()
    assert len(set(ticks))==len(ticks),ticks
    loss_ticks=page.locator('#loss .ytick text').all_text_contents()
    assert len(set(loss_ticks))==len(loss_ticks),loss_ticks
    page.screenshot(path=str(OUT/'desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    page.wait_for_timeout(350)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(OUT/'mobile.png'),full_page=True)
    assert not errors,errors
    result=dict(stage=data['status'].get('stage'),cycle=data['active_cycle'],
                process=data['process'],plots=4,zoom_preserved=True,browser_errors=errors,
                scores=data['panels'][-1],
                diagnostic_candidates=[r['name'] for r in data['study']['results']],
                live_seat_rendering=True)
    (OUT/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    browser.close()
