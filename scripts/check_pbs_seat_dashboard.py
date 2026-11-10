"""Browser check of both real dashboards and zoom with a synthetic test fixture."""
import json,time
from pathlib import Path
from playwright.sync_api import sync_playwright
root=Path(__file__).resolve().parents[1];out=root/'artifacts/pbs_seat_dashboard_check';out.mkdir(parents=True,exist_ok=True)
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='msedge',headless=True)
    page=browser.new_page(viewport=dict(width=1440,height=1150));errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    for port in (18805,18810):
        page.goto(f'http://localhost:{port}',wait_until='networkidle',timeout=60000)
        page.wait_for_function('typeof Plotly !== "undefined" && document.getElementById("wins")._fullLayout',timeout=60000)
        assert not errors,errors
        assert 'undefined' not in page.locator('#stage').inner_text()
        page.screenshot(path=str(out/f'{port}_live.png'),full_page=True)
    sample=dict(config=dict(arm='B'),active=dict(round=4,targets=50000,training_seconds=14400,evaluation_seconds=1600),
        status=dict(kind='collection_start',collecting_round=5,utc='test fixture'),training=[],evaluations=[])
    for i in range(1,5):
        sample['evaluations'].append(dict(round=i,label='test',training_seconds=3600*i,cumulative_targets=10000*i,
            games_per_seat=256,seconds=800,balanced_win_percent=47+i*.4,balanced_ci95=[46.4+i*.4,47.6+i*.4],
            seats=[dict(win_percent=48+i*.4,ci95=[47+i*.4,49+i*.4]),dict(win_percent=46+i*.4,ci95=[45+i*.4,47+i*.4])]))
    page.route('**/data',lambda r:r.fulfill(json=sample));page.reload(wait_until='networkidle')
    page.wait_for_function('document.getElementById("wins").data?.[0]?.x.length===4')
    before=page.evaluate('document.getElementById("wins")._fullLayout.xaxis.range')
    box=page.locator('#wins').bounding_box()
    page.mouse.move(box['x']+box['width']*.3,box['y']+100);page.mouse.down()
    page.mouse.move(box['x']+box['width']*.65,box['y']+250,steps=20);page.mouse.up()
    page.wait_for_timeout(300)
    after=page.evaluate('document.getElementById("wins")._fullLayout.xaxis.range')
    assert before!=after,(before,after)
    assert not errors,errors
    page.screenshot(path=str(out/'zoom_test.png'),full_page=True)
    sample.update(server_time=time.time()-960,
        status=dict(kind='query_label_progress',round=0,last=49,completed=50,
            budget_seconds=170,seconds=64,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(time.time()-965))),
        in_progress=dict(round=1,elapsed_seconds=2400,self_play_labels=1500,
            query_labels=286,refreshed_labels=50,query_pass=2))
    page.reload(wait_until='networkidle')
    page.wait_for_function('document.getElementById("stage").textContent.includes("Older labels refreshed: 50")')
    assert 'undefined' not in page.locator('#stage').inner_text()
    assert 'evaluation pool' not in page.locator('#stage').inner_text()
    assert 'VM clock differs by' in page.locator('#updated').inner_text()
    assert not errors,errors
    result=dict(passed=True,javascript_errors=errors,zoom_before=before,zoom_after=after)
    (out/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    browser.close()
