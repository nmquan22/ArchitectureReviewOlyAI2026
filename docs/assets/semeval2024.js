/* Complete offline reader: local theme, task search, figure zoom and copy. */
(()=>{
  const $=s=>document.querySelector(s), $$=s=>Array.from(document.querySelectorAll(s));
  const fold=s=>s.normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/gi,'d').toLowerCase();
  try{const theme=JSON.parse(localStorage.getItem('olyai2026-theme'));if(theme)document.documentElement.dataset.theme=theme}catch{}
  $('#theme-toggle').addEventListener('click',()=>{
    const theme=document.documentElement.dataset.theme==='dark'?'light':'dark';
    document.documentElement.dataset.theme=theme;
    try{localStorage.setItem('olyai2026-theme',JSON.stringify(theme))}catch{}
  });
  const menu=open=>{document.body.classList.toggle('menu-open',open);$('#menu-toggle').setAttribute('aria-expanded',String(open))};
  $('#menu-toggle').addEventListener('click',()=>menu(!document.body.classList.contains('menu-open')));
  $('#overlay').addEventListener('click',()=>menu(false));
  $$('.semeval-task-link,.semeval-extra-link').forEach(a=>a.addEventListener('click',()=>menu(false)));
  const tasks=$$('.task-review');
  const index=new Map(tasks.map(section=>[section.dataset.task,fold(section.textContent)]));
  $('#semeval-search').addEventListener('input',()=>{
    const words=fold($('#semeval-search').value).split(/\s+/).filter(Boolean);let count=0;
    $$('.semeval-task-link').forEach(a=>{a.hidden=!words.every(word=>(index.get(a.dataset.task)||'').includes(word));if(!a.hidden)count++});
    $('#semeval-search-status').textContent=words.length?`${count} ${document.body.dataset.reviewUnit||'task'} phù hợp · nội dung vẫn hiển thị đầy đủ`:'';
  });
  $$('article table').forEach(table=>{const wrap=document.createElement('div');wrap.className='table-scroll';table.before(wrap);wrap.appendChild(table)});
  $$('article pre').forEach(pre=>{
    const button=document.createElement('button');button.type='button';button.className='copy-code';button.textContent='Copy';button.setAttribute('aria-label','Copy block code');
    button.addEventListener('click',async()=>{try{await navigator.clipboard.writeText(pre.querySelector('code').textContent);button.textContent='Đã copy';setTimeout(()=>button.textContent='Copy',1600)}catch{button.textContent='Chọn code để copy'}});
    pre.appendChild(button);
  });
  const dialog=$('#figure-dialog');let opener=null;
  function openFigure(img){
    opener=img;$('#expanded-figure').src=img.src;$('#expanded-figure').alt=img.alt;
    const caption=img.closest('figure')?.querySelector('figcaption')?.cloneNode(true);
    caption?.querySelector('.figure-hint')?.remove();
    $('#expanded-caption').textContent=caption?.textContent.trim()||img.alt;
    dialog.showModal();
  }
  $$('article figure img').forEach(img=>{
    img.tabIndex=0;img.setAttribute('role','button');img.setAttribute('aria-haspopup','dialog');img.setAttribute('aria-label','Phóng to: '+img.alt);
    img.addEventListener('click',()=>openFigure(img));img.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();openFigure(img)}});
  });
  $('#close-figure').addEventListener('click',()=>dialog.close());
  dialog.addEventListener('click',e=>{if(e.target===dialog){const r=dialog.getBoundingClientRect();if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)dialog.close()}});
  dialog.addEventListener('close',()=>opener?.focus({preventScroll:true}));
  $('#print-review').addEventListener('click',()=>window.print());
  document.addEventListener('keydown',e=>{
    if(e.key==='Escape')menu(false);
    if(e.key==='/'&&!['INPUT','TEXTAREA'].includes(document.activeElement.tagName)&&!dialog.open){e.preventDefault();if(innerWidth<1000)menu(true);$('#semeval-search').focus()}
  });
  if('IntersectionObserver' in window){
    const observer=new IntersectionObserver(entries=>{entries.forEach(entry=>{if(entry.isIntersecting){$$('.semeval-task-link').forEach(a=>a.classList.toggle('active',a.dataset.task===entry.target.dataset.task))}})},{rootMargin:'-80px 0px -65% 0px'});
    tasks.forEach(task=>observer.observe(task));
  }
})();
