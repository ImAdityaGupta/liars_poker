"""Check the live read-only dashboard in Chromium, including rendered plots."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--url', default='http://localhost:18810')
    a = p.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True, channel='chrome')
        page = browser.new_page(viewport={'width': 1400, 'height': 1000})
        errors, failures = [], []
        page.on('pageerror', lambda e: errors.append(str(e)))
        page.on('requestfailed', lambda r: failures.append([r.url, r.failure]))
        page.goto(a.url, wait_until='domcontentloaded', timeout=45000)
        try:
            page.wait_for_function("document.querySelector('#scores tr') && document.querySelector('#p1 .main-svg')", timeout=20000)
        except Exception as exc:
            errors.append(str(exc))
        state = dict(stage=page.locator('#stage').inner_text(), detail=page.locator('#detail').inner_text(),
                     rows=page.locator('#scores tr').all_inner_texts(), errors=errors, failures=failures,
                     plots=page.locator('.js-plotly-plot').count())
        out = Path('artifacts/pbs_half_four_live_20261116')
        out.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(out/'dashboard.png'), full_page=True)
        print(json.dumps(state, indent=2))
        browser.close()
        assert not errors and state['rows'] and state['plots'] == 2, state


if __name__ == '__main__':
    main()
