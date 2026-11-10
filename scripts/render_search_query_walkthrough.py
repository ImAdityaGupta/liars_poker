"""Render the offline query-training visual and check its actual browser controls."""
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
page_path = ROOT/'docs/explainers/search_query_training_walkthrough.html'
destination = ROOT/'docs/figures/search_query_training_walkthrough.png'
with sync_playwright() as p:
    browser = p.chromium.launch(channel='chrome', headless=True)
    page = browser.new_page(viewport={'width':1440,'height':1100}, device_scale_factor=1.5)
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto(page_path.as_uri(), wait_until='load')
    for index in range(6):
        page.locator(f'[data-step="{index}"]').click()
        assert page.locator('#counter').inner_text() == f'Step {index+1} of 6'
        assert page.locator('#scene svg').count() == 1
    page.locator('#prev').click()
    assert 'fresh local solve' in page.locator('#step-title').inner_text()
    page.locator('#toggle-ranges').click()
    assert '35%' in page.locator('#ranges').inner_text()
    page.locator('#toggle-ranges').click()
    assert '75%' in page.locator('#ranges').inner_text()
    page.locator('[data-step="0"]').click()
    page.locator('#overview').screenshot(path=str(destination))
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    assert not errors, errors
    browser.close()
print(f'Created {destination}; all six steps, navigation and range toggle work.')
