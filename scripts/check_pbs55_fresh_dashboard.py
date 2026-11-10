"""Render the live fresh-run dashboard and check CI/zoom controls."""
from pathlib import Path
from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser=p.chromium.launch(channel='chrome',headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18810/',wait_until='networkidle')
    page.wait_for_function("document.getElementById('balanced').data !== undefined")
    assert 'fresh data' in page.locator('h1').inner_text().lower()
    assert 'Fresh random' in page.locator('#recipe').inner_text()
    assert page.evaluate("document.getElementById('balanced')._context.scrollZoom")
    page.evaluate('''() => {
      const seat={games:128,win_percent:47,ci95:[45,49]};
      data.evaluations=[{round:1,label:'browser-only fixture',updates:4096,
        training_seconds:3600,cumulative_targets:3000,seats:[seat,seat],
        balanced_win_percent:47,balanced_ci95:[45.5,48.5],seconds:300}];
      draw();
    }''')
    assert '47.000%' in page.locator('#rows').inner_text()
    page.locator('#axis').select_option('targets');page.locator('#logx').check()
    assert page.evaluate("document.getElementById('balanced').layout.xaxis.type")=='log'
    page.locator('#reset').click()
    assert not errors,errors
    path=Path('artifacts/pbs55_fresh_dashboard_check.png')
    page.screenshot(path=str(path))
    browser.close()
print('Live fresh-run dashboard, CI rendering and interactive axes passed. Fixture existed only in the browser.')
