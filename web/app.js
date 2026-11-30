/* Local-only reading state. No trackers, server API or third-party assets. */
(()=>{
  const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
  const key='olyai2026-progress-v1', themeKey='olyai2026-theme';
  const readJSON=(k,f)=>{try{return JSON.parse(localStorage.getItem(k))??f}catch{return f}};
  let done=readJSON(key,[]); if(!Array.isArray(done))done=[];
  const save=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{}};
  const ids=new Set((window.HANDBOOK_SEARCH||[]).filter(x=>x.track!=='guides').map(x=>x.id));
  done=done.filter(x=>ids.has(x));
  const update=()=>{
    $$('[data-id]').forEach(el=>el.classList.toggle('completed',done.includes(el.dataset.id)));
    $('#progress-summary').textContent=`${done.length} / 64 đã học`;$('#progress-bar').value=done.length;
    const b=$('#mark-done');if(b){const yes=done.includes(b.dataset.id);b.textContent=yes?'✓ Đã học · Bỏ đánh dấu':'Đánh dấu đã học';b.setAttribute('aria-pressed',String(yes))}
  };
  update();
  $('#mark-done')?.addEventListener('click',e=>{const id=e.currentTarget.dataset.id;done=done.includes(id)?done.filter(x=>x!==id):[...done,id];save(key,done);update()});
  const current=document.body.dataset.chapter;if(current)save('olyai2026-last',current);
  const last=readJSON('olyai2026-last',''),item=(window.HANDBOOK_SEARCH||[]).find(x=>x.id===last);
  if(item&&$('#resume-link')){$('#resume-link').href=item.path;$('#resume-link').textContent='Đọc tiếp: '+item.title.split(':')[0]}
  const stored=readJSON(themeKey,null);
  if(stored)document.documentElement.dataset.theme=stored;
  $('#theme-toggle').addEventListener('click',()=>{const dark=(document.documentElement.dataset.theme||'light')!=='dark';document.documentElement.dataset.theme=dark?'dark':'light';save(themeKey,dark?'dark':'light')});
  const menu=(open)=>{document.body.classList.toggle('menu-open',open);$('#menu-toggle').setAttribute('aria-expanded',String(open))};
  $('#menu-toggle').addEventListener('click',()=>menu(!document.body.classList.contains('menu-open')));
  $('#overlay').addEventListener('click',()=>menu(false));
  document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false);if(e.key==='/'&&!['INPUT','TEXTAREA'].includes(document.activeElement.tagName)){e.preventDefault();if(innerWidth<1000)menu(true);$('#nav-search').focus()}});
  const fold=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/Đ/g,'D').toLowerCase();
  const searchData=new Map((window.HANDBOOK_SEARCH||[]).map(x=>[x.id,fold(x.title+' '+x.text)]));let track='all';
  function search(){const tokens=fold($('#nav-search').value).split(/\s+/).filter(Boolean);let count=0;
    $$('.nav-item').forEach(el=>{const visible=(track==='all'||el.dataset.track===track||(!tokens.length&&el.dataset.track==='guides'))&&tokens.every(t=>(searchData.get(el.dataset.id)||'').includes(t));el.hidden=!visible;if(visible)count++});
    $$('.nav-group').forEach(el=>el.hidden=!Array.from(el.querySelectorAll('.nav-item')).some(x=>!x.hidden));
    $$('.topic-card').forEach(el=>el.hidden=(track!=='all'&&el.dataset.track!==track)||!tokens.every(t=>(searchData.get(el.dataset.id)||'').includes(t)));
    $$('.track-card').forEach(el=>el.hidden=!Array.from(el.querySelectorAll('.topic-card')).some(x=>!x.hidden));
    $('#search-status').textContent=tokens.length?`${count} bài phù hợp`:'';
  }
  $('#nav-search').addEventListener('input',search);
  $$('.track-filters button').forEach(b=>b.addEventListener('click',()=>{track=b.dataset.filter;$$('.track-filters button').forEach(x=>x.classList.toggle('active',x===b));search()}));
  $$('pre').forEach(pre=>{const b=document.createElement('button');b.className='copy-code';b.textContent='Copy';b.setAttribute('aria-label','Copy code');b.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(pre.querySelector('code').textContent);b.textContent='Đã copy';setTimeout(()=>b.textContent='Copy',1600)}catch{b.textContent='Chọn code để copy'}});pre.appendChild(b)});
  $('article')?.querySelectorAll('table').forEach(t=>{const wrap=document.createElement('div');wrap.className='table-scroll';t.before(wrap);wrap.appendChild(t)});
  $('#print-page')?.addEventListener('click',()=>window.print());
  $('#export-progress').addEventListener('click',()=>{const blob=new Blob([JSON.stringify({version:1,done,last:readJSON('olyai2026-last','')},null,2)],{type:'application/json'});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='olympic-ai-reading-progress.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)});
  $('#import-progress').addEventListener('change',async e=>{try{const f=e.target.files[0];if(!f)return;const p=JSON.parse(await f.text());if(p.version!==1||!Array.isArray(p.done))throw Error('Định dạng không hợp lệ');done=[...new Set(p.done.filter(x=>ids.has(x)))];save(key,done);if(ids.has(p.last))save('olyai2026-last',p.last);update();$('#search-status').textContent='Đã nhập tiến độ'}catch{$('#search-status').textContent='Không đọc được file tiến độ'}e.target.value=''});
  $('.nav-item.current')?.scrollIntoView({block:'center'});
})();
