// npm install --no-save jsdom@26.1.0 katex@0.16.22 in a temporary QA directory.
// Tests DOM behavior and TeX syntax; does not replace a real browser rendering review.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict');
const {JSDOM}=require('jsdom'),katex=require('katex');
const root=path.resolve(__dirname,'..'),docs=path.join(root,'docs');
function page(file){
 const dom=new JSDOM(fs.readFileSync(path.join(docs,file),'utf8'),{url:'https://example.test/ArchitectureReviewOlyAI2026/'+file,runScripts:'outside-only'});
 const w=dom.window;w.eval(fs.readFileSync(require.resolve('katex'),'utf8'));w.HTMLDialogElement.prototype.showModal=function(){this.open=true};w.HTMLDialogElement.prototype.close=function(){this.open=false};w.eval(fs.readFileSync(path.join(docs,'assets/v2-search.js'),'utf8'));w.eval(fs.readFileSync(path.join(docs,'assets/v2.js'),'utf8'));return dom;
}
const total=['cvv2','nlpv2'].reduce((n,t)=>n+JSON.parse(fs.readFileSync(path.join(root,'content',t,'catalogue.json'),'utf8')).length,0);
const index=page('v2/index.html'),w=index.window,d=w.document;
assert.equal(w.V2_SEARCH.length,total);assert.equal(d.querySelectorAll('.card:not(.pending)').length,total);
function search(s){const e=d.querySelector('#search');e.value=s;e.dispatchEvent(new w.Event('input'));return [...d.querySelectorAll('.searchresult')].map(x=>x.href)}
const a=search('tiếng'),b=search('TIENG');assert(a.length>0);assert.deepEqual(a,b);search('');assert.equal(d.querySelector('#chapternav').hidden,false);
d.querySelector('#theme').click();assert(d.body.classList.contains('dark'));d.querySelector('#theme').click();assert(!d.body.classList.contains('dark'));
d.querySelector('#menu').click();assert.equal(d.querySelector('#menu').getAttribute('aria-expanded'),'true');d.dispatchEvent(new w.KeyboardEvent('keydown',{key:'Escape',bubbles:true}));assert(!d.body.classList.contains('menuopen'));
const chapter=page('v2/cvv2/001-mae.html'),c=chapter.window.document;
c.querySelector('#done').click();assert(JSON.parse(chapter.window.localStorage.getItem('architecture-v2-read')).includes('cvv2-001'));c.querySelector('#done').click();assert.equal(JSON.parse(chapter.window.localStorage.getItem('architecture-v2-read')).length,0);
const first=c.querySelector('article img');first.click();assert(c.querySelector('#figure-dialog').open);assert.equal(c.querySelector('#figure-dialog img').src,first.src);c.querySelector('#closefigure').click();assert(!c.querySelector('#figure-dialog').open);
assert(c.querySelector('.katex'));assert(c.querySelector('.copy'));
let equations=0;const parseErrors=[];
for(const track of ['cvv2','nlpv2'])for(const file of fs.readdirSync(path.join(docs,'v2',track)).filter(x=>x.endsWith('.html'))){
 const dom=new JSDOM(fs.readFileSync(path.join(docs,'v2',track,file),'utf8'));
 for(const e of dom.window.document.querySelectorAll('.math')){try{katex.renderToString(e.dataset.tex,{throwOnError:true,strict:'ignore',trust:false})}catch(err){parseErrors.push({file,tex:e.dataset.tex,error:err.rawMessage})}equations++}dom.window.close();
}
assert.equal(equations,total);assert.deepEqual(parseErrors,[]);
const result={equations_checked:equations,search:'accent/case parity',progress:'toggle and persistence',theme:'toggle',menu:'open/escape',figures:'dialog source and close',code:'copy button exists',scope:'JSDOM functional checks and KaTeX syntax; no pixel/browser-layout claim'};
fs.writeFileSync(path.join(root,'outputs/v2/reader-qa.json'),JSON.stringify(result,null,2)+'\n');console.log(result);index.window.close();chapter.window.close();
