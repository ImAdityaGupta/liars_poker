import copy
import importlib.util
import json
import os
from pathlib import Path
import unittest

from scripts.monitor_cfr69_allocation_calibration import HTML


EDGE = Path(os.environ.get('PROGRAMFILES(X86)', 'C:/Program Files (x86)')) / 'Microsoft/Edge/Application/msedge.exe'


@unittest.skipUnless(importlib.util.find_spec('playwright') and EDGE.exists(), 'Playwright and Edge required')
class DashboardBrowserTests(unittest.TestCase):
    def test_render_filter_failed_refresh_and_resize(self):
        from playwright.sync_api import sync_playwright

        errors = []
        requests = []
        data = {'status': 'complete', 'case': 1, 'case_count': 1, 'wall_s': 1,
                'charts': {'breadth': [], 'cost': [], 'roots': [], 'edges': []},
                'arms': [], 'summary': [], 'colors': {'B8': '#0072b2', 'N8Ref': '#009e73'},
                'training': {'status': 'Live', 'arms_with_logs': 2,
                             'summaries': [{'arm': arm, 'status': 'running', 'iteration': 100}
                                           for arm in ('B8_L3', 'N8Ref_L3')],
                             'rotation': {}, 'extra_rotations': [], 'publisher': {'status': 'running'},
                             'evaluation': {'results': [
                                 {'arm': 'N8Ref_L3', 'iteration': 10, 'snapshot': '0010i',
                                  'exploitability_estimate': 0.10, 'low': 0.08, 'high': 0.12,
                                  'games_per_seat': 2000},
                                 {'arm': 'N8Ref_L3', 'iteration': 100, 'snapshot': '0100i',
                                  'exploitability_estimate': 0.04, 'low': 0.02, 'high': 0.06,
                                  'games_per_seat': 4000}], 'status': {}},
                             'fork_edge_origins': {},
                             'rows': [{'arm': arm, 'iteration': iteration, 'roots_total': 100 + iteration,
                                       'roots_player1': 20, 'roots_player2': 80, 'edges': 200000,
                                       'edges_per_root': 100, 'cost_ratio': 2}
                                      for arm in ('B8_L3', 'N8Ref_L3') for iteration in range(1, 101)]}}
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(executable_path=str(EDGE), headless=True)
            try:
                page = browser.new_page(viewport={'width': 1400, 'height': 1000})
                page.on('pageerror', lambda error: errors.append(str(error)))

                def respond(route):
                    if '/data.json' not in route.request.url:
                        route.fulfill(body=HTML, content_type='text/html')
                        return
                    requests.append(route.request.url)
                    if len(requests) == 3:
                        route.fulfill(status=503, body='temporarily unavailable')
                    else:
                        route.fulfill(body=json.dumps(copy.deepcopy(data)), content_type='application/json',
                                      headers={'ETag': f'"version-{len(requests)}"'})

                page.route('http://dashboard.test/**', respond)
                page.goto('http://dashboard.test/', wait_until='domcontentloaded')
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertEqual(page.locator('.axis-y').count(), 15)
                self.assertEqual(page.locator('#screen').input_value(), 'plateau')
                page.locator('#screen').select_option('new')
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertEqual(page.locator('#series-count').inner_text(), '1 of 1 shown')
                page.locator('#series-options input[data-arm="N8Ref_L3"]').uncheck()
                self.assertEqual(page.locator('#series-count').inner_text(), '0 of 1 shown')
                page.locator('#series-options input[data-arm="N8Ref_L3"]').check()
                self.assertIn('Traversal microbatch', page.locator('#train-batch').evaluate("canvas => canvas.parentElement.innerText"))
                run_table = page.locator('#runs').inner_text()
                self.assertIn('0.0400 [0.0200, 0.0600]', run_table)
                self.assertIn('4000', run_table)
                self.assertIn('0100i', run_table)
                self.assertNotIn('0.1000 [0.0800, 0.1200]', run_table)
                image = page.locator('#train-total').evaluate('(canvas)=>canvas.toDataURL()')
                self.assertGreater(len(image), 1000)
                page.locator('#refresh').click()
                page.wait_for_function("document.getElementById('connection').textContent.includes('Keeping previous charts')")
                self.assertEqual(page.locator('#train-total').evaluate('(canvas)=>canvas.toDataURL()'), image)
                page.locator('#screen').select_option('new')
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertIn('N8Ref_L3', page.locator('#runs').inner_text())
                self.assertNotIn('B8_L3', page.locator('#runs').inner_text())
                data['training']['summaries'].extend(
                    {'arm': arm, 'status': 'complete', 'iteration': iteration}
                    for arm, iteration in [('C', 10000), ('M', 15000),
                                           ('D', 34000), ('D24', 35000)])
                data['training']['rows'].extend([
                    {'arm': 'D', 'iteration': 34000, 'roots_total': 10,
                     'roots_player1': 2, 'roots_player2': 8, 'edges': 10000000,
                     'edges_per_root': 1000000, 'cost_ratio': 1,
                     'total_cumulative_edges': 6010000000},
                    {'arm': 'D24', 'iteration': 35000, 'roots_total': 10,
                     'roots_player1': 2, 'roots_player2': 8, 'edges': 20000000,
                     'edges_per_root': 2000000, 'cost_ratio': 1,
                     'total_cumulative_edges': 9020000000},
                ])
                data['training']['fork_edge_origins'] = {
                    'D': {'iteration': 30000, 'total_edges': 6000000000},
                    'D24': {'iteration': 33000, 'total_edges': 9000000000}}
                data['training']['evaluation']['results'] = [
                    {'arm': arm, 'iteration': iteration, 'training_min': minutes,
                     'snapshot': f'{iteration:08d}i', 'exploitability_estimate': value,
                     'low': value - 0.01, 'high': value + 0.01,
                     'games_per_seat': 2000}
                    for arm, iteration, minutes, value in [
                        ('C', 10000, 5, 0.4), ('M', 15000, 30, 0.3),
                        ('D', 34000, 400, 0.2), ('D24', 35000, 450, 0.15)]]
                data['depth1_call'] = {'results': [
                    {'arm': 'J', 'exploitability_estimate': 0.33},
                    {'arm': 'S', 'exploitability_estimate': 0.29}]}
                page.evaluate("""() => { const original=window.graph; window.plotDomains={};
                    window.graph=function(id, plot, ...args) {
                        if(id.startsWith('eval-')) window.plotDomains[id]={
                            x:plot.xDomain,y:plot.yDomain,hideReferences:plot.hideReferences};
                        return original(id, plot, ...args);
                    }; }""")
                page.locator('#plateau-tab').click()
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertEqual(page.locator('#screen').input_value(), 'plateau')
                page.locator('#series-none').click()
                page.locator('#series-options input[data-arm="D"]').check()
                page.locator('#series-options input[data-arm="D24"]').check()
                page.wait_for_function("document.getElementById('runs').textContent.includes('D24')")
                self.assertNotIn('C', [cell.inner_text() for cell in page.locator('#runs tr td:first-child').all()])
                self.assertNotIn('M', [cell.inner_text() for cell in page.locator('#runs tr td:first-child').all()])
                self.assertEqual(page.evaluate("window.plotDomains['eval-iteration'].x"), [33750, 35250])
                self.assertEqual(page.evaluate("window.plotDomains['eval-time'].x"), [395, 455])
                self.assertAlmostEqual(page.evaluate("window.plotDomains['eval-iteration'].y[0]"), 0.1358)
                self.assertAlmostEqual(page.evaluate("window.plotDomains['eval-iteration'].y[1]"), 0.2163)
                self.assertTrue(page.evaluate("window.plotDomains['eval-time'].hideReferences"))
                edge_domain = page.evaluate("window.plotDomains['eval-edges'].x")
                self.assertAlmostEqual(edge_domain[0], 5.7095)
                self.assertAlmostEqual(edge_domain[1], 9.471)
                page.locator('[data-chart="eval-iteration"] [data-zoom="in"]').click()
                zoomed = page.evaluate("window.plotDomains['eval-iteration'].x")
                self.assertLess(zoomed[1] - zoomed[0], 35250 - 33750)
                page.locator('#refresh').click()
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertEqual(page.evaluate("window.plotDomains['eval-iteration'].x"), zoomed)
                page.locator('[data-chart="eval-iteration"] [data-zoom="reset"]').click()
                self.assertEqual(page.evaluate("window.plotDomains['eval-iteration'].x"), [33750, 35250])
                bounds = page.locator('#eval-iteration').bounding_box()
                center_x = bounds['x'] + bounds['width'] / 2
                center_y = bounds['y'] + bounds['height'] / 2
                page.mouse.move(center_x, center_y)
                page.mouse.down()
                page.mouse.move(center_x + 45, center_y, steps=4)
                page.mouse.up()
                self.assertLess(page.evaluate("window.plotDomains['eval-iteration'].x[0]"), 33750)
                page.locator('[data-chart="eval-iteration"] [data-zoom="reset"]').click()
                page.locator('#eval-time').hover(position={'x': 300, 'y': 220})
                page.mouse.wheel(0, -300)
                page.wait_for_function("window.plotDomains['eval-time'].x[1] - window.plotDomains['eval-time'].x[0] < 60")
                page.locator('[data-chart="eval-time"] [data-zoom="reset"]').click()
                self.assertEqual(page.evaluate("window.plotDomains['eval-time'].x"), [395, 455])
                current_arms = ('S8X2_K24', 'S8X2_K24_B16', 'S8X2_K24_L1', 'S8X2_K24_B16_L1')
                data['training']['summaries'].extend(
                    {'arm': arm, 'status': 'running', 'iteration': 46656} for arm in current_arms)
                data['training']['rows'].extend(
                    {'arm': arm, 'iteration': 46656, 'roots_total': 100, 'roots_player1': 20,
                     'roots_player2': 80, 'edges': 24000000, 'edges_per_root': 240000,
                     'cost_ratio': 2} for arm in current_arms)
                page.locator('#screen').select_option('all')
                page.wait_for_function("document.getElementById('connection').textContent.startsWith('Live')")
                self.assertEqual(page.locator('#series-count').inner_text(),
                                 f'4 of {len(data["training"]["summaries"])} shown')
                for arm in current_arms:
                    self.assertTrue(page.locator(f'#series-options input[data-arm="{arm}"]').is_checked())
                self.assertFalse(page.locator('#series-options input[data-arm="D"]').is_checked())
                count = len(requests)
                page.set_viewport_size({'width': 1000, 'height': 900})
                page.wait_for_timeout(400)
                self.assertEqual(len(requests), count)
                self.assertEqual(errors, [])
            finally:
                browser.close()


if __name__ == '__main__':
    unittest.main()
