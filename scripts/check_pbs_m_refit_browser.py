"""Check live refit dashboard rendering without changing the GPU job."""
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/m_refit_dashboard_20261125');out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1400,'height':1000})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18113/refit',wait_until='domcontentloaded')
    page.wait_for_selector('#fitplot .plot-container',timeout=30000)
    page.wait_for_selector('#coverage .plot-container',timeout=30000)
    assert not errors,errors
    assert 'per-hand targets' in page.locator('#targets').inner_text()
    data=page.evaluate("fetch('/api/refit').then(r=>r.json())")
    assert data['dataset']['rows']==32768
    page.screenshot(path=str(out/'refit.png'),full_page=True)
    print({'stage':data['status'].get('stage'),'process':data['process'],
        'plots':page.locator('.js-plotly-plot').count(),'browser_errors':errors})
    browser.close()
