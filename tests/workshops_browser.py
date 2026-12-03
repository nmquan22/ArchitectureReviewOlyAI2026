"""Exercise real navigation overflow, content, images and controls in Chromium."""
from functools import partial
from http.server import ThreadingHTTPServer,SimpleHTTPRequestHandler
from pathlib import Path
import json,os,threading
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'outputs/workshops-qa';OUT.mkdir(parents=True,exist_ok=True)
class Quiet(SimpleHTTPRequestHandler):
 def log_message(self,*args):pass
server=ThreadingHTTPServer(('127.0.0.1',0),partial(Quiet,directory=str(ROOT)));threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}/';cat=json.loads((ROOT/'content/workshops/catalogue.json').read_text());checks=[]
try:
 with sync_playwright() as pw:
  launch={'headless':True,'args':['--no-sandbox']}
  if os.environ.get('PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH'):launch['executable_path']=os.environ['PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH']
  browser=pw.chromium.launch(**launch);page=browser.new_page(viewport={'width':1440,'height':960});errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
  for item in cat:
   slug=item['slug'];page.goto(base+f'workshops/{slug}/?review=1#task-2',wait_until='networkidle')
   page.wait_for_url(f'**/docs/workshops/{slug}/?review=1#task-2')
   assert page.locator('.task-review').count()==item['topics']
   assert page.locator('.section-navigation a').count()==4+len(cat)
   assert page.locator('.section-navigation [aria-current]').inner_text()==item['label']
   images=page.locator('article figure img');images.evaluate_all("els=>els.forEach(i=>i.loading='eager')")
   page.wait_for_function("[...document.querySelectorAll('article figure img')].every(i=>i.complete&&i.naturalWidth>0)")
   images.first.click();assert page.locator('#figure-dialog').evaluate('e=>e.open');page.keyboard.press('Escape')
   search=page.locator('#semeval-search');search.fill('zznomatchingphrasezz');assert page.locator('.semeval-task-link:visible').count()==0
   search.fill('');assert page.locator('.semeval-task-link:visible').count()==item['topics']
   assert page.locator('.task-review').count()==item['topics']
   pdf=page.request.get(base+f'docs/workshops/{slug}/'+item['pdf']);assert pdf.ok and pdf.body().startswith(b'%PDF-')
   checks.append(slug+': complete content, attributed figures, zoom, search, PDF and root deep link')
  for width in [360,390,768,1440]:
   page.set_viewport_size({'width':width,'height':960})
   for path in ['docs/index.html','docs/semeval2024/','docs/semeval2026/','docs/v2/','docs/projects/','docs/workshops/pbvs2026/','docs/workshops/datacv2026/']:
    page.goto(base+path,wait_until='networkidle');nav=page.locator('.section-navigation')
    box=nav.bounding_box();assert box and box['x']>=0 and box['x']+box['width']<=width,(path,width,box)
    rows=nav.locator('a').evaluate_all('els=>els.map(e=>e.getBoundingClientRect().top)');assert max(rows)-min(rows)<1,(path,width,'wrapped links')
    assert not page.evaluate('document.documentElement.scrollWidth>innerWidth'),(path,width,'body overflow')
    active=nav.locator('[aria-current]');r=active.bounding_box();assert r and r['x']>=box['x']-1 and r['x']+r['width']<=box['x']+box['width']+1,(path,width,'active tab clipped')
    if width<=768:assert nav.evaluate('e=>e.scrollWidth>e.clientWidth'),(path,width,'expected overflow')
   checks.append(f'{width}px: all tabs on one row, active tab revealed, no page overflow across all readers')
  page.set_viewport_size({'width':390,'height':960});page.goto(base+'docs/index.html',wait_until='networkidle');nav=page.locator('.section-navigation')
  page.get_by_role('button',name='Cuộn chuyên mục sang phải').click();page.wait_for_function("document.querySelector('.section-navigation').scrollLeft>40")
  page.get_by_role('button',name='Mở danh sách chuyên mục').click();assert page.locator('#section-nav-menu').is_visible()
  page.keyboard.press('Escape');assert not page.locator('#section-nav-menu').is_visible()
  page.get_by_role('button',name='Mở danh sách chuyên mục').click();page.locator('#section-nav-menu').get_by_role('link',name=cat[-1]['label'],exact=True).click();page.wait_for_load_state('networkidle')
  assert '/'+cat[-1]['slug']+'/' in page.url
  page.screenshot(path=str(OUT/'mobile-datacv.png'))
  nav=page.locator('.section-navigation');nav.locator('[aria-current]').focus();page.keyboard.press('Home');assert page.evaluate('document.activeElement.textContent')=='Ôn tập'
  page.keyboard.press('End');assert page.evaluate('document.activeElement.textContent')==cat[-1]['label']
  page.get_by_role('button',name='Mở danh sách chuyên mục').click();page.screenshot(path=str(OUT/'mobile-menu.png'));page.keyboard.press('Escape')
  checks.append('Arrow scrolling, expandable/collapsible list, cross-workshop click and Home/End keyboard navigation')
  page.set_viewport_size({'width':1440,'height':960});page.goto(base+'docs/workshops/fgvc13/#task-1',wait_until='networkidle')
  page.screenshot(path=str(OUT/'desktop-fgvc.png'));page.locator('#theme-toggle').click();assert page.evaluate('document.documentElement.dataset.theme')=='dark';page.screenshot(path=str(OUT/'desktop-fgvc-dark.png'))
  nav=page.locator('.section-navigation');nav.evaluate('e=>e.scrollLeft=0');box=nav.bounding_box();before=nav.evaluate('e=>e.scrollLeft');url=page.url
  page.mouse.move(box['x']+box['width']-20,box['y']+20);page.mouse.down();page.mouse.move(box['x']+20,box['y']+20,steps=15);page.mouse.up()
  assert nav.evaluate('e=>e.scrollLeft')>before+50 and page.url==url
  checks.append('Dark theme and mouse drag scroll without accidental link navigation')
  assert not errors,errors;browser.close()
 report={'passed':True,'checks':checks,'page_errors':errors};(OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False))
finally:server.shutdown();server.server_close()
