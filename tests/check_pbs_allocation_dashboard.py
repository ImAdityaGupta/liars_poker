"""Browser check for the live allocation comparison and preserved results."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

edge = Path(os.environ.get('PROGRAMFILES(X86)', 'C:/Program Files (x86)'))/'Microsoft/Edge/Application/msedge.exe'
with sync_playwright() as p:
    browser = p.chromium.launch(executable_path=str(edge), headless=True)
    page = browser.new_page(viewport={'width': 1440, 'height': 1000})
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.goto('http://localhost:18813/', wait_until='domcontentloaded')
    page.locator('#allocation-panel').wait_for(state='visible', timeout=60000)
    page.wait_for_function("document.querySelector('#allocation-behavior').data !== undefined")
    assert page.locator('#allocation-scores tr').count() == 3
    assert page.locator('#five-table tr').count() == 5
    assert page.locator('#attack-scores tr').count() == 4
    assert 'Stopped at user request' in page.locator('#attack-stage').inner_text()
    assert 'undefined' not in page.locator('#allocation-status').inner_text()
    assert page.evaluate("document.querySelector('#allocation-behavior')._fullLayout.xaxis.title.text") == 'Final CFR+ updates on fixed expanded tree'
    page.locator('#allocation-category').select_option('Pair')
    page.locator('#allocation-current').check()
    page.wait_for_function("document.querySelector('#allocation-behavior').data.length === 5")
    assert page.evaluate("document.querySelector('#allocation-behavior').data.at(-1).name") == 'C5 saved final'
    page.evaluate("Plotly.relayout('allocation-behavior', {'xaxis.range':[1024,2048]})")
    assert page.evaluate("document.querySelector('#allocation-behavior')._fullLayout.xaxis.range") == [1024,2048]
    assert not errors, errors
    print(json.dumps(dict(stage=page.locator('#allocation-status').inner_text(),
                          allocation_rows=3, historic_rows=9, category_and_current_controls=True,
                          zoom=True, errors=errors)))
    browser.close()
