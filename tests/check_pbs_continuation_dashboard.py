"""Check the live dashboard in Edge, including preserved historical panels."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

edge=Path(os.environ.get('PROGRAMFILES(X86)','C:/Program Files (x86)'))/'Microsoft/Edge/Application/msedge.exe'
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=str(edge),headless=True)
    page=browser.new_page(viewport={'width':1400,'height':1000});errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18813/',wait_until='networkidle')
    page.locator('#continuation-attack-panel').wait_for(state='visible')
    page.wait_for_function("document.querySelector('#attack-chart').data !== undefined")
    assert page.locator('#attack-scores tr').count()==4
    assert page.locator('#five-table tr').count()==5
    assert 'undefined' not in page.locator('#attack-stage').inner_text()
    assert page.evaluate("document.querySelector('#attack-chart')._fullLayout.xaxis.title.text")=='Independent frontier continuations scored (per seat)'
    assert page.evaluate("document.querySelector('#attack-chart')._context.scrollZoom")
    assert not errors,errors
    print(json.dumps(dict(stage=page.locator('#attack-stage').inner_text(),historical_rows=5,new_rows=4,errors=errors)))
    browser.close()
