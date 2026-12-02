"""Check current research tables render and the page has no JavaScript errors."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/context_dashboard_check');out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18113/context',wait_until='domcontentloaded')
    page.wait_for_function("document.querySelectorAll('#dense tr').length === 4")
    assert page.locator('#decisions tr').count()==4
    assert page.locator('#audit tr').count()==4
    assert page.locator('#final tr').count()==4
    assert page.locator('#extended tr').count()==15
    assert 'Connection error' not in page.locator('#stage').inner_text()
    page.screenshot(path=str(out/'desktop.png'))
    page.set_viewport_size({'width':420,'height':900})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    assert not errors,errors
    print(dict(stage=page.locator('#stage').inner_text(),dense_rows=4,decision_rows=4,audit_rows=4,errors=errors))
    browser.close()
