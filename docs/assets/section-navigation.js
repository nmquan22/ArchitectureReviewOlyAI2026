/* Shared, single-row switcher. Native horizontal scrolling works without JS. */
(()=>{
 document.querySelectorAll('[data-section-nav]').forEach(shell=>{
  const nav=shell.querySelector('.section-navigation'),steps=[...shell.querySelectorAll('[data-nav-step]')];
  const picker=shell.querySelector('.section-nav-picker'),menu=shell.querySelector('.section-nav-menu');
  const behavior=matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth';
  const reveal=link=>{
   const n=nav.getBoundingClientRect(),r=link.getBoundingClientRect();
   if(r.left<n.left+6)nav.scrollLeft-=n.left+6-r.left;
   else if(r.right>n.right-6)nav.scrollLeft+=r.right-n.right+6;
  };
  function refresh(){
   const overflow=nav.scrollWidth>nav.clientWidth+2;
   steps.forEach(b=>b.hidden=!overflow);
   steps[0].disabled=nav.scrollLeft<=1;
   steps[1].disabled=nav.scrollLeft+nav.clientWidth>=nav.scrollWidth-2;
  }
  steps.forEach(b=>b.addEventListener('click',()=>nav.scrollBy({left:Number(b.dataset.navStep)*Math.max(100,nav.clientWidth*.7),behavior})));
  nav.addEventListener('scroll',refresh,{passive:true});
  nav.addEventListener('focusin',e=>{if(e.target.matches('a'))reveal(e.target)});
  nav.addEventListener('keydown',e=>{
   if(!e.target.matches('a')||!['ArrowLeft','ArrowRight','Home','End'].includes(e.key))return;
   const links=[...nav.querySelectorAll('a')],i=links.indexOf(e.target);
   const next=e.key==='Home'?0:e.key==='End'?links.length-1:Math.min(links.length-1,Math.max(0,i+(e.key==='ArrowRight'?1:-1)));
   e.preventDefault();links[next].focus({preventScroll:true});reveal(links[next]);
  });
  function close(){menu.hidden=true;picker.setAttribute('aria-expanded','false');picker.setAttribute('aria-label','Mở danh sách chuyên mục')}
  picker.hidden=false;
  picker.addEventListener('click',()=>{
   if(!menu.hidden){close();return}
   menu.hidden=false;picker.setAttribute('aria-expanded','true');picker.setAttribute('aria-label','Thu gọn danh sách chuyên mục');
  });
  document.addEventListener('click',e=>{if(!shell.contains(e.target))close()});
  shell.addEventListener('keydown',e=>{if(e.key==='Escape'&&!menu.hidden){close();picker.focus()}});
  menu.addEventListener('click',e=>{if(e.target.closest('a'))close()});
  let drag=null,suppressClick=false;
  nav.addEventListener('pointerdown',e=>{if(e.pointerType==='mouse'&&e.button===0)drag={x:e.clientX,left:nav.scrollLeft,moved:false}});
  window.addEventListener('pointermove',e=>{
   if(!drag)return;
   if(Math.abs(e.clientX-drag.x)>5)drag.moved=true;
   if(drag.moved){nav.classList.add('is-dragging');nav.scrollLeft=drag.left-(e.clientX-drag.x);e.preventDefault()}
  });
  const endDrag=()=>{if(!drag)return;suppressClick=drag.moved;drag=null;nav.classList.remove('is-dragging');setTimeout(()=>suppressClick=false,0)};
  window.addEventListener('pointerup',endDrag);window.addEventListener('pointercancel',endDrag);
  nav.addEventListener('click',e=>{if(suppressClick){e.preventDefault();e.stopImmediatePropagation()}},true);
  if('ResizeObserver' in window)new ResizeObserver(refresh).observe(nav);
  window.addEventListener('resize',refresh,{passive:true});
  requestAnimationFrame(()=>{refresh();const active=nav.querySelector('[aria-current="page"]');if(active)reveal(active);refresh()});
 });
})();
