"""Check served comparison UI, including a synthetic completed-cohort payload."""
from pathlib import Path
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser=p.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport={'width':1400,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18810/',wait_until='networkidle')
    page.wait_for_function("document.getElementById('depthpanel').style.display==='block'")
    assert 'depth' in page.locator('#depthstate').inner_text().lower()
    page.evaluate('''() => {
      const seats=[{games:128,win_percent:48,ci95:[46,50]},{games:128,win_percent:44,ci95:[42,46]}];
      data.depth_comparison.curves=[2,4].map(d=>({label:'Depth '+d,opening_depth:d,n:128,seats,
        balanced_win_percent:46,balanced_ci95:[44.5,47.5],seconds:900}));
      drawDepth();
    }''')
    assert page.locator('#depthrows tr').count()==2
    assert page.evaluate("document.getElementById('depthwins').data.length")==4
    assert page.evaluate("document.getElementById('depthwins')._context.scrollZoom")
    assert not errors,errors
    out=Path('artifacts/pbs55_depth_comparison_20261106');out.mkdir(parents=True,exist_ok=True)
    page.locator('#depthpanel').screenshot(path=str(out/'dashboard_layout_check.png'))
    print('Live dashboard and synthetic CI rendering passed; synthetic scores were browser-only.')
    browser.close()
