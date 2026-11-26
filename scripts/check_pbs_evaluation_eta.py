"""Check ETA rendering on the live dashboards without changing GPU work."""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.pbs_evaluation_eta import evaluation_forecast


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview', action='store_true')
    args = parser.parse_args()
    ports = (18805, 18810)
    if args.preview:
        for port in ports:
            data = json.loads(Path(f'artifacts/pbs_eta_{port}_input.json').read_text(encoding='utf-8-sig'))
            print(json.dumps(dict(port=port, forecast=evaluation_forecast(data))))
        return

    from playwright.sync_api import sync_playwright
    output = Path('artifacts/pbs_evaluation_eta_check')
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport=dict(width=1440, height=1000))
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        for port in ports:
            with urllib.request.urlopen(f'http://localhost:{port}/data', timeout=30) as response:
                data = json.load(response)
            eta = data['next_evaluation']
            assert eta['state'] in ('training', 'evaluating'), eta
            page.goto(f'http://localhost:{port}', wait_until='domcontentloaded', timeout=60000)
            page.wait_for_function('document.getElementById("nextEvalTime").textContent.includes("local")', timeout=60000)
            assert not errors, errors
            text = page.locator('#nextEval').inner_text()
            assert 'undefined' not in text and 'NaN' not in text, text
            page.screenshot(path=str(output / f'{port}.png'))
            print(json.dumps(dict(port=port, forecast=eta, rendered=text)))
        page.evaluate("data.next_evaluation={state:'unavailable',reason:'Run paused'};drawNextEvaluation()")
        assert page.locator('#nextEvalTime').inner_text() == 'Run paused'
        browser.close()
    (output / 'result.json').write_text(json.dumps(dict(passed=True, javascript_errors=errors)))


if __name__ == '__main__':
    main()
