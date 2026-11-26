"""Ensure the live cold-run dashboard renders all plots and reports live state."""
from pathlib import Path
from playwright.sync_api import sync_playwright
OUT=Path('artifacts/sog_explainer_browser');OUT.mkdir(parents=True,exist_ok=True)
with sync_playwright() as p:
    b=p.chromium.launch(headless=True,channel='chrome');page=b.new_page(viewport={'width':1350,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18812',wait_until='networkidle')
    page.wait_for_selector('#gap .plot-container');page.wait_for_selector('#batches .plot-container')
    assert 'untrained' in page.locator('body').inner_text()
    assert not errors,errors
    data=page.evaluate("fetch('/api/state').then(r=>r.json())")
    assert data['worker_alive'],data
    page.screenshot(path=str(OUT/'cold_dashboard.png'),full_page=True)
    print({'stage':data['status'].get('stage'),'worker_alive':data['worker_alive'],'round':data['status'].get('round'),'plots':page.locator('.js-plotly-plot').count(),'browser_errors':errors})
    b.close()
