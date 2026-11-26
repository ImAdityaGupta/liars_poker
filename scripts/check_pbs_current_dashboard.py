"""Real-browser check of the new monitor; no GPU work."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,channel='chrome');page=browser.new_page(viewport={'width':1400,'height':1000})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18810',wait_until='domcontentloaded',timeout=45000)
    page.wait_for_function("document.querySelectorAll('.js-plotly-plot').length===4",timeout=20000)
    report=dict(stage=page.locator('#stage').inner_text(),detail=page.locator('#detail').inner_text(),
                pilot=page.locator('#pilotstage').inner_text(),errors=errors)
    out=Path('artifacts/pbs_current_half_live_20261116');out.mkdir(parents=True,exist_ok=True)
    page.screenshot(path=str(out/'dashboard.png'),full_page=True);print(json.dumps(report,indent=2));browser.close()
    assert not errors and 'error' not in report['stage'].lower()
