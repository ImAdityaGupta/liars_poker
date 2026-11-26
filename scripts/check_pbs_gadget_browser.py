"""Check that the live comparison has labeled plots, tables and working zoom."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/gadget_regularization_dashboard_20261125');out.mkdir(exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1100});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18113/',wait_until='domcontentloaded')
    page.wait_for_selector('#wins .plot-container',timeout=30000)
    page.wait_for_selector('#gap .plot-container',timeout=30000)
    assert 'G100' in page.locator('#scores').inner_text()
    assert 'Historical 8192' in page.locator('#scores').inner_text()
    assert page.locator('#scores tr').count() == 9
    for row in page.locator('#scores tr').all():
        assert 'Tail:' in row.inner_text() and 'Played beyond:' in row.inner_text()
        assert 'pending' not in row.locator('td').nth(1).inner_text()
    assert not errors,errors
    page.evaluate("Plotly.relayout('wins',{'xaxis.range':[-.1,1.1],'yaxis.range':[45,55]})")
    assert page.evaluate("document.getElementById('wins').layout.yaxis.range") == [45,55]
    page.evaluate("Plotly.relayout('wins',{'xaxis.autorange':true,'yaxis.autorange':true})")
    page.screenshot(path=str(out/'dashboard.png'),full_page=True)
    print(dict(errors=errors,plots=page.locator('.js-plotly-plot').count(),state=page.locator('#state').inner_text()))
    browser.close()
