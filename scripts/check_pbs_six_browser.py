"""Validate readable, interactive engineering charts on the live dashboard."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/pbs_uniform_six_20261129');out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1100});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18114/',wait_until='domcontentloaded')
    page.wait_for_selector('#speed .plot-container',timeout=45000)
    assert page.locator('#categories tr').count()==6
    assert page.evaluate("document.querySelector('#opening').data.map(t=>t.name)") == ['High card','Pair','Two pair','Trips','Full house','Quads']
    assert page.evaluate("document.querySelector('#rare').data.length") == 4
    assert page.evaluate("document.querySelector('#high-ranks').data.length") == 6
    assert page.evaluate("document.querySelector('#pair-ranks').data.length") == 6
    assert page.evaluate("document.querySelector('#response').data.length") == 4
    assert page.evaluate("document.querySelector('#response').data[0].y.some(Number.isFinite)")
    page.select_option('#response-claim','11')
    page.wait_for_function("document.querySelector('#response').layout.title.text.includes('pair 6')")
    page.locator('#logx').check()
    page.wait_for_function("document.querySelector('#speed').layout.xaxis.type === 'log'")
    page.evaluate("Plotly.relayout('speed', {'xaxis.range':[0,1]})")
    assert page.evaluate("document.querySelector('#speed').layout.xaxis.range") == [0,1]
    assert 'Completed global CFR+' in page.evaluate("document.querySelector('#speed').layout.xaxis.title.text")
    page.select_option('#policy','current')
    page.wait_for_function("document.querySelector('#opening').layout.title.text.startsWith('Current-iterate')")
    page.select_option('#policy','average')
    page.locator('#reset').click()
    page.screenshot(path=str(out/'dashboard_desktop.png'),full_page=True)
    page.set_viewport_size({'width':440,'height':900})
    page.screenshot(path=str(out/'dashboard_mobile.png'),full_page=True)
    assert not errors,errors
    print(dict(errors=errors,status=page.locator('#stage').inner_text(),categories=page.locator('#categories tr').count(),checkpoint=page.locator('#checkpoint').inner_text()))
    browser.close()
