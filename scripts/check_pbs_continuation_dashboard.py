"""Browser check: data, readable axes, preserved zoom and narrow layout."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/continuation_dashboard_check');out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1100});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18113/games',wait_until='domcontentloaded')
    page.wait_for_function("document.querySelector('#speed tr') && document.querySelector('#fitplot')._fullLayout")
    assert page.locator('#error').inner_text()==''
    assert 'RMSE' in page.evaluate("document.querySelector('#fitplot').layout.yaxis.title.text")
    page.evaluate("Plotly.relayout('fitplot',{'xaxis.range':[100,500]})")
    page.wait_for_timeout(4500)
    assert page.evaluate("document.querySelector('#fitplot').layout.xaxis.range")==[100,500]
    page.screenshot(path=str(out/'desktop.png'),full_page=True)
    page.set_viewport_size({'width':420,'height':900});page.wait_for_timeout(300)
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    assert not errors,errors
    print(dict(stage=page.locator('#stage').inner_text(),disk=page.locator('#disk').inner_text(),errors=errors,zoom_preserved=True))
    browser.close()
