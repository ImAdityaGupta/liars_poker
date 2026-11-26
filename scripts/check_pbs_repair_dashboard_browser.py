"""Check the deployed dashboard visually and exercise real Plotly zoom."""
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

out=Path('artifacts/pbs_repair_dashboard_check');out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(headless=True,channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':1100})
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto('http://localhost:18810',wait_until='domcontentloaded',timeout=45000)
    page.wait_for_function("document.getElementById('fixed')._fullLayout !== undefined",timeout=30000)
    assert page.locator('#connection').inner_text()=='Connected'
    axes=page.evaluate("['fixed','attacks'].map(id=>{let l=document.getElementById(id)._fullLayout;return [l.xaxis.title.text,l.yaxis.title.text]})")
    assert all(x and y for x,y in axes)
    # Drag in the plot area, then check that the change survives refresh.
    box=page.locator('#fixed .nsewdrag').bounding_box();assert box
    page.mouse.move(box['x']+box['width']*.35,box['y']+box['height']*.2)
    page.mouse.down();page.mouse.move(box['x']+box['width']*.65,box['y']+box['height']*.8,steps=12);page.mouse.up()
    page.wait_for_timeout(400)
    zoom=page.evaluate("document.getElementById('fixed')._fullLayout.xaxis.range")
    assert zoom[1]-zoom[0]<90,zoom
    page.wait_for_timeout(5500)
    assert page.evaluate("document.getElementById('fixed')._fullLayout.xaxis.range")==zoom
    page.locator('#reset').click();page.wait_for_timeout(300)
    y=page.evaluate("document.getElementById('fixed')._fullLayout.yaxis.range")
    assert min(y)<=0 and max(y)>=1,y
    page.locator('#diagnostics summary').click()
    page.wait_for_function("document.getElementById('local')._fullLayout !== undefined")
    assert not errors,errors
    page.screenshot(path=str(out/'dashboard.png'),full_page=True)
    result=dict(stage=page.locator('#stage').inner_text(),completed=page.locator('#games').inner_text(),axes=axes,
                drag_zoom_range=zoom,zoom_survives_refresh=True,errors=errors)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));browser.close()
