"""Check the live equal-edge panel and its interactive behavior trace."""
import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

edge=Path(os.environ.get('PROGRAMFILES(X86)','C:/Program Files (x86)'))/'Microsoft/Edge/Application/msedge.exe'
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=str(edge),headless=True)
    page=browser.new_page(viewport={'width':1440,'height':1000});errors=[]
    page.on('pageerror',lambda error:errors.append(str(error)))
    page.goto('http://localhost:18813/',wait_until='domcontentloaded')
    page.locator('#equal-edge-panel').wait_for(state='visible',timeout=60000)
    page.wait_for_function("document.querySelector('#equal-behavior').data !== undefined")
    assert page.locator('#equal-scores tr').count()==2
    assert 'C2: saved uniform four-ply' in page.locator('#equal-scores tr').first.inner_text()
    assert page.locator('#allocation-scores tr').count()==3
    assert page.locator('#five-table tr').count()==5
    assert 'undefined' not in page.locator('#equal-stage').inner_text()
    assert 'Indefinite' in page.locator('#stage').inner_text()
    assert '+64 per seat' in page.locator('#live-scores').inner_text()
    assert 'C2 uniform four-ply' in page.locator('#live-scores').inner_text()
    page.locator('#equal-category').select_option('Pair');page.locator('#equal-current').check()
    page.wait_for_function("document.querySelector('#equal-behavior').data.length === 3")
    assert page.evaluate("document.querySelector('#equal-behavior')._fullLayout.xaxis.title.text")=='Final CFR+ updates on fixed expanded tree'
    page.evaluate("Plotly.relayout('equal-behavior', {'xaxis.range':[1024,2048]})")
    assert page.evaluate("document.querySelector('#equal-behavior')._fullLayout.xaxis.range")==[1024,2048]
    assert not errors,errors
    print(json.dumps(dict(stage=page.locator('#equal-stage').inner_text(),saved_c2=True,controls=True,zoom=True,errors=errors)))
    browser.close()
