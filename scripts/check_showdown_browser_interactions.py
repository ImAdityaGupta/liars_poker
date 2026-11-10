"""Exercise actual served dashboards in Chromium, including pointer gestures."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-html', action='store_true')
    parser.add_argument('--probe', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = root / 'artifacts/dashboard_interactions'
    out.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel='msedge', headless=True)
        for port in (18805, 18806, 18807):
            page = browser.new_page(viewport={'width': 1440, 'height': 1000})
            errors = []
            page.on('pageerror', lambda error: errors.append(str(error)))
            if args.local_html:
                import sys
                sys.path.insert(0, str(root))
                from scripts.monitor_showdown_rotation import page as rotation_page
                html = ((root / 'visuals/showdown_meta_dashboard.html').read_text(encoding='utf-8')
                        if port == 18807 else rotation_page())
                page.route(f'http://localhost:{port}/', lambda route, request, html=html: route.fulfill(body=html, content_type='text/html'))
            page.goto(f'http://localhost:{port}/')
            # Local proxies refresh HTML once a minute, independently of data.
            for _ in range(18):
                if page.evaluate("typeof axisTicks === 'function'"):break
                page.wait_for_timeout(5000)
                page.reload()
            assert page.evaluate("typeof axisTicks === 'function'"), (port,'stale HTML cache')
            key = '0' if port == 18807 else "'gapChart'"
            canvas = '#chart0' if port == 18807 else '#gapChart'
            selector = '[data-chart="0"]' if port == 18807 else '[data-zoom="gapChart"]'
            page.wait_for_function(f'chartRanges.has({key})', timeout=30000)
            read = lambda: page.evaluate(f'Array.from(chartViews.get({key}) || chartRanges.get({key}))')
            before = read()
            ticks_before=page.locator(canvas).get_attribute('data-ticks')
            page.locator(selector + '[data-action="xin"]').click()
            after = read()
            print(json.dumps({'port': port, 'button_changed_view': before != after, 'errors': errors}), flush=True)
            if args.probe:
                page.close()
                continue
            assert before != after, (port, 'zoom button did nothing')
            # A tight view must introduce new, readable labels on BOTH axes.
            page.evaluate(f"chartViews.set({key},[{(before[0]+before[1])/2}*.995,{(before[0]+before[1])/2}*1.005,{(before[2]+before[3])/2}*.995,{(before[2]+before[3])/2}*1.005]);"+('chart(currentScores,0)' if port==18807 else 'render(latest)'))
            tight=json.loads(page.locator(canvas).get_attribute('data-ticks'))
            assert all(len(set(tight[axis]))>=2 for axis in ('x','y')), (port,tight)
            assert json.dumps(tight)!=ticks_before
            page.evaluate(f'chartViews.delete({key});'+('chart(currentScores,0)' if port==18807 else 'render(latest)'))
            if port==18806:
                assert page.locator('#forkComparison').is_visible()
                assert 'Control' in page.locator('#forkScores').inner_text()
                assert 'Lower LR' in page.locator('#forkScores').inner_text()
                assert 'More regret fitting' in page.locator('#forkScores').inner_text()
                page.locator('#forkComparison').screenshot(path=str(out/'4v5_comparison.png'))
            page.locator(canvas).scroll_into_view_if_needed()
            box = page.locator(canvas).bounding_box()
            x, y = box['x'] + box['width'] * .6, box['y'] + box['height'] * .5
            page.mouse.move(x, y)
            page.mouse.wheel(0, -180)
            page.wait_for_timeout(150)
            wheel = read()
            assert wheel != after, (port, 'wheel did nothing')
            page.mouse.down()
            page.mouse.move(x + 70, y + 20, steps=5)
            page.mouse.up()
            assert read() != wheel, (port, 'drag did nothing')
            retained = read()
            page.evaluate('chart(currentScores,0)' if port == 18807 else 'render(latest)')
            assert read() == retained, (port, 'redraw lost zoom')
            page.locator(canvas).dblclick(position={'x': box['width'] * .6, 'y': box['height'] * .5})
            assert read() == before, (port, 'reset failed')
            page.screenshot(path=str(out / f'{port}.png'), full_page=True)
            assert not errors, errors
            page.close()
        browser.close()


if __name__ == '__main__':
    main()
