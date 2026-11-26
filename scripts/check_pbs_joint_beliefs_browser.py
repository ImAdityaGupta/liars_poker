"""Exercise the local explainer in a real browser; no remote assets."""
from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1280,'height':1000},device_scale_factor=1)
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((root/'docs/explainers/pbs_joint_beliefs.html').as_uri())
    page.locator('#reveal').click()
    assert '⅓ ace' in page.locator('#toyExplanation').inner_text()
    assert '33.33%' in page.locator('#m1bar').inner_text()
    page.locator('#deck').select_option('two')
    page.locator('#x').evaluate("e => {e.value='100'; e.dispatchEvent(new Event('input'));}")
    assert 'impossible' in page.locator('#joint').inner_text()
    page.locator('#deck').select_option('four');page.locator('#reset').click()
    page.locator('#fullY').evaluate("e => {e.value='15'; e.dispatchEvent(new Event('input'));}")
    page.wait_for_function("document.getElementById('fullYText').textContent === '1.5'")
    page.locator('#fullMatrix').hover(position={'x':120,'y':150})
    assert 'conditional' in page.locator('#cellDetail').inner_text()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    out=root/'artifacts/pbs55_saved_models_20261110';out.mkdir(parents=True,exist_ok=True)
    page.screenshot(path=str(out/'belief_visual_desktop.png'),full_page=True)
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    page.screenshot(path=str(out/'belief_visual_mobile.png'),full_page=True)
    assert not errors,errors
    browser.close()
print('Browser checks passed: presets, impossible evidence, full matrix, hover, desktop/mobile overflow; no JS errors.')
