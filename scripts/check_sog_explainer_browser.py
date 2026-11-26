"""Local browser smoke check for the explainer and benchmark chart grouping."""
import ast
from pathlib import Path
from urllib.request import urlopen

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/sog_explainer_browser'
OUT.mkdir(parents=True, exist_ok=True)

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True, channel='chrome')
    page = browser.new_page(viewport={'width': 1280, 'height': 900})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto((ROOT / 'docs/explainers/sog_growing_resolver.html').as_uri())
    for stage in range(3):
        page.locator(f'[data-stage="{stage}"]').click()
        assert page.locator('#treeDrawing rect').count() == 5 + 3 * stage
        assert page.locator(f'[data-stage="{stage}"]').get_attribute('aria-pressed') == 'true'
    page.locator('#updatesInput').evaluate("e => { e.value=4; e.dispatchEvent(new Event('input')); }")
    assert page.locator('#updatesValue').inner_text() == '4,096'
    assert '8×' in page.locator('#updateCopy').inner_text()
    for step in range(4):
        page.locator(f'[data-step="{step}"]').click()
        assert page.locator('#handoffTitle').inner_text()
    assert 'P1: a' in page.locator('#history').inner_text()
    for phase in range(5):
        page.locator(f'[data-phase="{phase}"]').click()
        assert page.locator('#learningMetric').inner_text()
    page.locator('[data-phase="2"]').click()
    page.screenshot(path=str(OUT / 'desktop.png'), full_page=True)
    for width in (390, 320):
        page.set_viewport_size({'width': width, 'height': 844})
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'), width
        page.locator('[data-stage="1"]').click()
    page.screenshot(path=str(OUT / 'mobile.png'), full_page=True)
    assert not errors, errors

    source = ast.parse((ROOT / 'scripts/monitor_pbs_sog.py').read_text(encoding='utf8'))
    html = next(ast.literal_eval(n.value) for n in source.body
                if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'PAGE' for t in n.targets))
    base = dict(stage='timing', last=-1, batch=32, fused=True, refresh=1, chunk=16384,
                seconds=3.5, setup_seconds=.5, peak_gib=2.4, roots_per_second=9.14)
    payload = dict(status={}, validation={}, time='test', rounds=[], evals=[], recipe={},
                   bench=[dict(base, updates=32), dict(base, updates=64)])
    with urlopen('http://127.0.0.1:18811/plotly.js', timeout=15) as response:
        plotly_js = response.read()
    page.route('http://sog.local/plotly.js', lambda r: r.fulfill(body=plotly_js, content_type='application/javascript'))
    page.route('http://sog.local/api/state', lambda r: r.fulfill(json=payload))
    page.route('http://sog.local/', lambda r: r.fulfill(body=html, content_type='text/html'))
    page.goto('http://sog.local/')
    page.wait_for_function("document.getElementById('speed').data?.length === 2")
    names = page.locator('#speed').evaluate('e => e.data.map(t => t.name)')
    assert any('32 updates' in n for n in names) and any('64 updates' in n for n in names), names
    assert not errors, errors
    browser.close()

print('PASS: growth, update budget, handoff, learning, mobile layout, and separate benchmark update budgets.')
