"""Chromium regression checks for all editions and responsive five-tab navigation."""
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json,os,threading
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/site-qa';OUT.mkdir(parents=True,exist_ok=True)
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args): pass
server=None
base=os.environ.get('PREVIEW_BASE_URL')
if not base:
    server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT)))
    threading.Thread(target=server.serve_forever,daemon=True).start()
    base=f'http://127.0.0.1:{server.server_port}/'
checks=[]
try:
    with sync_playwright() as pw:
        launch={'headless':True,'args':['--no-sandbox']}
        if os.environ.get('PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH'):
            launch['executable_path']=os.environ['PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH']
        browser=pw.chromium.launch(**launch)
        context=browser.new_context(viewport={'width':1440,'height':1000},permissions=['clipboard-read','clipboard-write'])
        page=context.new_page();errors=[]
        page.on('pageerror',lambda e:errors.append(str(e)))
        for year,count in [(2025,11),(2026,13)]:
            page.goto(base+f'semeval{year}/?check=public#task-3',wait_until='networkidle')
            page.wait_for_url(f'**/docs/semeval{year}/?check=public#task-3')
            assert page.locator('.task-review').count()==count
            assert page.locator('.architecture-stage').count()==4*count
            assert page.locator('.copy-code').count()==count+1
            nav=page.get_by_role('navigation',name='Chuyên mục')
            assert nav.get_by_role('link').count()==5
            assert nav.locator('[aria-current="page"]').inner_text()==f'SemEval {year}'
            imgs=page.locator('article figure img')
            imgs.evaluate_all("els=>els.forEach(i=>i.loading='eager')")
            page.wait_for_function("[...document.querySelectorAll('article figure img')].every(i=>i.complete&&i.naturalWidth>0)")
            assert imgs.count()==count
            chosen=imgs.nth(2);chosen.click()
            assert page.locator('#figure-dialog').evaluate('e=>e.open')
            assert page.locator('#expanded-figure').evaluate('e=>e.src')==chosen.evaluate('e=>e.src')
            page.screenshot(path=str(OUT/f'semeval{year}-figure.png'))
            page.keyboard.press('Escape')
            code=page.locator('article pre').nth(3)
            code.locator('.copy-code').click()
            assert page.evaluate('navigator.clipboard.readText()')==code.locator('code').inner_text()
            search=page.locator('#semeval-search');search.fill('BiLSTM')
            assert page.locator('.semeval-task-link:visible').count()>0
            search.fill('')
            page.goto(base+f'docs/semeval{year}/',wait_until='networkidle')
            page.screenshot(path=str(OUT/f'semeval{year}-desktop.png'))
            checks.append(f'{year}: root alias, {count} tasks/crops, copy, zoom and search')
        for width in [360,390,768,1440]:
            page.set_viewport_size({'width':width,'height':950})
            for path in ['docs/index.html','docs/semeval2024/index.html','docs/semeval2025/index.html','docs/semeval2026/index.html','docs/workshops2026/index.html','docs/v2/index.html','docs/projects/index.html']:
                page.goto(base+path,wait_until='networkidle')
                nav=page.get_by_role('navigation',name='Chuyên mục')
                for link in nav.get_by_role('link').all():
                    assert link.is_visible(),(width,path,'hidden tab')
                    box=link.bounding_box()
                    assert box and box['x']>=0 and box['x']+box['width']<=width,(width,path,box)
                assert not page.evaluate('document.documentElement.scrollWidth>innerWidth'),(width,path,'overflow')
            page.goto(base+'docs/semeval2026/',wait_until='networkidle')
            if width<1000:
                page.locator('#menu-toggle').click()
                page.locator('.semeval-task-link[data-task="13"]').click()
                assert page.locator('#menu-toggle').get_attribute('aria-expanded')=='false'
                page.wait_for_timeout(250)
            page.screenshot(path=str(OUT/f'semeval-editions-{width}.png'))
            checks.append(f'{width}px: all five tabs visible; study/SemEval/workshops/V2/projects fit')
        # Follow the top bar, rather than merely checking href strings.
        for label in ['SemEval 2025','SemEval 2024','SemEval 2026','Workshops NLP 2026','Ôn tập']:
            page.get_by_role('navigation',name='Chuyên mục').get_by_role('link',name=label,exact=True).click()
            page.wait_for_load_state('networkidle')
            assert page.locator('.section-navigation [aria-current="page"]').inner_text()==label
        checks.append('Five-way tab navigation, preserving the README study view')
        assert not errors,errors
        browser.close()
    report={'passed':True,'checks':checks,'page_errors':errors,'scope':'Reader UI and public-route behavior; no model training or leaderboard reproduction.'}
    (OUT/'editions-browser-qa.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
finally:
    if server:
        server.shutdown();server.server_close()
