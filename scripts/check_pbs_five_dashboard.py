"""Browser check of the live five-candidate queue, labels, and zoom controls."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1000})
    errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18813',wait_until='domcontentloaded',timeout=45000)
    page.wait_for_function("document.querySelectorAll('#five-table tr').length===5",timeout=45000)
    page.wait_for_function("document.getElementById('five-p1').data?.length===5",timeout=20000)
    page.wait_for_function("document.getElementById('five-opening-chart').data?.length===6",timeout=20000)
    assert page.locator('#five-opening-table tr').count()==5
    assert '69.16%' in page.locator('#five-opening-table').inner_text()
    assert 'exact deal weighting' in page.evaluate("document.getElementById('five-opening-chart').layout.xaxis.title.text")
    assert page.locator('#c4-hybrid-panel').is_visible()
    assert page.locator('#c4-hybrid-scores tr').count()==2
    assert 'not exploitability' in page.locator('#c4-hybrid-panel').inner_text()
    assert page.locator('header h1').inner_text()=='Five frozen-M search candidates'
    assert page.locator('#five-table tr.current').count()==1
    assert '4096' in page.locator('#five-search-section').inner_text().replace(',','')
    for seat in ('p1','p2'):
        assert page.evaluate(f"document.getElementById('five-{seat}').layout.xaxis.title.text")=='Completed public trajectories in this seat'
        page.evaluate(f"Plotly.relayout('five-{seat}',{{'xaxis.range':[1,32]}})")
        assert page.evaluate(f"document.getElementById('five-{seat}').layout.xaxis.range")==[1,32]
    assert page.locator('#study-scores tr[data-candidate="projected256k"]').count()==1
    out=Path('artifacts/five_search_dashboard_check');out.mkdir(exist_ok=True)
    page.screenshot(path=str(out/'desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(300)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    result=dict(stage=page.locator('#five-stage').inner_text(),errors=errors,rows=5,zoom=True,historical_results=True)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    browser.close()
