"""Check the live two-matrix report, including seat labels and narrow layout."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/frozen_matrix_20261126');out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1100});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18113/',wait_until='domcontentloaded')
    page.wait_for_selector('#balanced tbody tr',timeout=30000)
    for name in ('balanced','seats'):
        assert page.locator(f'#{name} tbody tr').count()==7
        assert page.locator(f'#{name} td').count()==49
    assert '50.701%' in page.locator('#balanced').inner_text()
    assert '51.936%' in page.locator('#seats').inner_text()
    assert '50.533%' in page.locator('#seats').inner_text()
    assert page.locator('#samples tr').count()==19
    assert 'G0' in page.locator('#balanced').inner_text()
    assert 'retained; no more games' in page.locator('#samples').inner_text()
    assert page.locator('#g0').inner_text()
    page.screenshot(path=str(out/'matrix_desktop.png'),full_page=True)
    page.set_viewport_size({'width':420,'height':900})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth + 2')
    page.screenshot(path=str(out/'matrix_mobile.png'),full_page=True)
    assert not errors,errors
    print(dict(errors=errors,state=page.locator('#state').inner_text(),
        stage=page.locator('#stage').inner_text(),games=page.locator('#games').inner_text()))
    browser.close()
