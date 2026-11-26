"""Live dashboard: clear labels, reference rows and persistent interactive zoom."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

edge=Path(os.environ.get('PROGRAMFILES(X86)','C:/Program Files (x86)'))/'Microsoft/Edge/Application/msedge.exe'
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=str(edge),headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1100})
    errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto('http://localhost:18113/',wait_until='domcontentloaded')
    page.wait_for_function("document.querySelector('#opening')._fullLayout !== undefined",timeout=60000)
    assert page.locator('#results tr').count()>=4
    assert 'undefined' not in page.locator('#detail').inner_text()
    assert page.evaluate("document.querySelector('#opening')._fullLayout.xaxis.title.text")=='CFR+ updates on final fixed tree'
    page.locator('#prefix').select_option('2')
    page.evaluate("Plotly.relayout('opening', {'xaxis.range':[1024,2048]})")
    page.wait_for_timeout(6500)
    assert page.evaluate("document.querySelector('#opening')._fullLayout.xaxis.range")==[1024,2048]
    assert not errors,errors
    print(json.dumps(dict(worker=page.locator('#state').inner_text(),detail=page.locator('#detail').inner_text(),
                          zoom_preserved=True,errors=errors)))
    page.screenshot(path='artifacts/large_solver_20261125/dashboard.png',full_page=True)
    browser.close()
