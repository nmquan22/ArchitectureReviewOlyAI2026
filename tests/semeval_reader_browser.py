"""Real Chromium checks for the study/SemEval reader (requires Playwright)."""
from functools import partial
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
import json, os, threading
from playwright.sync_api import sync_playwright

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/site-qa';OUT.mkdir(parents=True,exist_ok=True)
class Quiet(SimpleHTTPRequestHandler):
    def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT)))
threading.Thread(target=server.serve_forever,daemon=True).start()
root_base=f'http://127.0.0.1:{server.server_port}/'
base=root_base+'docs/'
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
        page.goto(root_base,wait_until='networkidle')
        page.wait_for_url('**/docs/')
        assert page.locator('h1').inner_text()=='Architecture Review — Olympic AI 2026'
        assert page.locator('.readme-index').get_by_text('NLP —32 chủ đề',exact=True).count()==1
        page.screenshot(path=str(OUT/'study-desktop.png'))
        page.get_by_role('navigation',name='Chuyên mục').get_by_role('link',name='SemEval 2024',exact=True).click()
        page.wait_for_url('**/semeval2024/index.html')
        assert page.locator('.task-review').count()==10
        assert page.locator('.architecture-stage').count()==40
        assert page.locator('.copy-code').count()==13
        page.locator('article img').evaluate_all("images=>images.forEach(img=>img.loading='eager')")
        page.wait_for_function("[...document.querySelectorAll('article img')].every(i=>i.complete && i.naturalWidth>0)")
        assert page.locator('article img').count()==13
        checks+=['Root Pages route -> README study view','Study -> SemEval tab navigation','10 tasks / 40 stages / 13 code blocks','13 images loaded']
        page.screenshot(path=str(OUT/'semeval-desktop.png'))
        search=page.locator('#semeval-search')
        def results(q):
            search.fill(q)
            return page.locator('.semeval-task-link:visible').evaluate_all('els=>els.map(e=>e.dataset.task)')
        assert results('so sánh số')==results('SO SANH SO')
        assert len(results('BiLSTM'))>0
        assert len(results('zzznosuchtaskxyz'))==0
        assert page.locator('.task-review').count()==10
        search.fill('')
        checks.append('Vietnamese accent/case search; full article preserved')
        page.locator('.semeval-task-link[data-task="8"]').click()
        page.wait_for_timeout(250)
        assert page.url.endswith('#task-8')
        page.screenshot(path=str(OUT/'task8-desktop.png'))
        code=page.locator('article pre').first
        code.locator('.copy-code').click()
        assert page.evaluate('navigator.clipboard.readText()')==code.locator('code').inner_text()
        checks.append('Copy exact code to clipboard')
        image=page.locator('article figure img').nth(7)
        image.click()
        assert page.locator('#figure-dialog').evaluate('e=>e.open')
        assert page.locator('#expanded-figure').evaluate('e=>e.src')==image.evaluate('e=>e.src')
        page.screenshot(path=str(OUT/'figure-zoom.png'))
        page.keyboard.press('Escape')
        assert not page.locator('#figure-dialog').evaluate('e=>e.open')
        assert image.evaluate('e=>e===document.activeElement')
        checks.append('Figure dialog / Escape / focus restoration')
        page.locator('#theme-toggle').click()
        assert page.locator('html').get_attribute('data-theme')=='dark'
        page.goto(base+'semeval2024/index.html')
        assert page.locator('html').get_attribute('data-theme')=='dark'
        page.screenshot(path=str(OUT/'semeval-dark.png'))
        page.locator('#theme-toggle').click()
        checks.append('Theme persistence and toggle')
        for path in ['nlp/05-bilstm-attention.html','v2/index.html','v2/nlpv2/045-numnet.html','projects/index.html']:
            page.goto(base+path,wait_until='domcontentloaded')
            nav=page.get_by_role('navigation',name='Chuyên mục')
            assert nav.get_by_role('link',name='Ôn tập',exact=True).count()==1
            nav.get_by_role('link',name='SemEval 2024',exact=True).click()
            page.wait_for_url('**/semeval2024/index.html')
        checks.append('Shared section bar from core, V2 and projects')
        for width in [390,768,1440]:
            page.set_viewport_size({'width':width,'height':900})
            page.goto(base+'semeval2024/index.html',wait_until='networkidle')
            page.wait_for_timeout(100)
            overflow=page.evaluate('document.documentElement.scrollWidth > innerWidth')
            assert not overflow, f'Horizontal page overflow at {width}'
            nav=page.locator('.section-navigation')
            box=nav.bounding_box();assert box and box['x']>=0 and box['x']+box['width']<=width
            rows=nav.locator('a').evaluate_all('els=>els.map(e=>Math.round(e.getBoundingClientRect().top))')
            assert len(set(rows))==1
            if width<1000:
                page.locator('#menu-toggle').click()
                assert page.locator('#menu-toggle').get_attribute('aria-expanded')=='true'
                page.locator('.semeval-task-link[data-task="7"]').click()
                assert page.locator('#menu-toggle').get_attribute('aria-expanded')=='false'
                page.keyboard.press('/')
                assert page.locator('#semeval-search').evaluate('e=>e===document.activeElement')
                page.keyboard.press('Escape')
                assert page.locator('#menu-toggle').get_attribute('aria-expanded')=='false'
                page.wait_for_timeout(250)
            page.screenshot(path=str(OUT/f'semeval-{width}.png'))
            page.goto(base,wait_until='networkidle')
            assert not page.evaluate('document.documentElement.scrollWidth > innerWidth'),f'README overflow at {width}'
        checks.append('390 / 768 / 1440 responsive layout, mobile menu and shortcuts')
        page.goto(root_base+'semeval2024/?review=qa#task-8',wait_until='networkidle')
        page.wait_for_url('**/docs/semeval2024/?review=qa#task-8')
        assert page.locator('#task-8').count()==1
        checks.append('Public SemEval alias preserves query and task anchor')
        assert not errors, errors
        browser.close()
    report={'passed':True,'browser':'Chromium','checks':checks,'page_errors':errors,'scope':'Reader/navigation/layout only; no model training or paper-score reproduction.'}
    (OUT/'browser-qa.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(report,ensure_ascii=False))
finally:server.shutdown();server.server_close()
