"""Check the fixed-opponent panel remains distinct from historical own-D1."""
from pathlib import Path
import json
from playwright.sync_api import sync_playwright

with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1400,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18813',wait_until='domcontentloaded',timeout=45000)
    page.wait_for_function("document.getElementById('block-chart').data?.length===2",timeout=45000)
    assert page.locator('#block-section').is_visible()
    assert '51.936%' in page.locator('#block-scores').inner_text()
    assert '49.467%' in page.locator('#block-scores').inner_text()
    assert 'not exploitability' in page.locator('#block-section').inner_text()
    assert page.locator('#block-d1-section').is_visible()
    assert 'Eight independent past-draw particles' in page.locator('#block-d1-section').inner_text()
    page.wait_for_function("document.getElementById('block-d1-chart').data?.length===2",timeout=15000)
    assert page.evaluate("document.getElementById('block-d1-chart').layout.xaxis.title.text")=='Trajectories included in score (per seat)'
    assert 'outcomes saved' in page.locator('#block-d1-progress').inner_text()
    assert 'included in score' in page.locator('#block-d1-progress').inner_text()
    assert page.locator('#study-scores tr[data-candidate="projected256k"]').count()==1
    page.set_viewport_size({'width':390,'height':844});page.wait_for_timeout(300)
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    assert not errors,errors
    out=Path('artifacts/matrix_blocks_dashboard_check');out.mkdir(exist_ok=True)
    page.screenshot(path=str(out/'mobile.png'),full_page=True)
    result=dict(errors=errors,block_panel_visible=True,historical_scores_retained=True)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    browser.close()
