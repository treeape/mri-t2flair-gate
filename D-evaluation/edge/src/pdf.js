// Read only the rendered PDF.js text layer of the course demo. No new request or permission.
(() => {
  'use strict';
  const {lookup, match}=globalThis.ShortPDF;
  const allowed=()=>window===top && location.origin==='https://cn.overleaf.com' &&
    location.pathname==='/project/__PROJECT_ID__';
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  let generation=0, box, cleanup;
  function clear(){
    generation++;
    cleanup?.();
    cleanup=null;
    box?.remove();
    box=null;
  }
  function readLayer(layer,rule){
    const nodes=[],walker=document.createTreeWalker(layer,NodeFilter.SHOW_TEXT);
    while(walker.nextNode()) nodes.push(walker.currentNode);
    const found=match(rule,nodes.map(n=>n.nodeValue));
    if(!found) return null;
    const range=document.createRange();
    range.setStart(nodes[found.start[0]],found.start[1]);
    range.setEnd(nodes[found.end[0]],found.end[1]);
    // Only draw short, single-line highlights.
    const rect=range.getBoundingClientRect();
    if(!(rect.width>0 && rect.height>0 && rect.height<layer.clientHeight*.04 &&
         rect.width<layer.clientWidth*.42)) return null;
    return {rect,changed:found.changed};
  }
  function center(viewer,rect) {
    const viewport=viewer.getBoundingClientRect();
    viewer.scrollTop+=rect.top+rect.height/2-viewport.top-viewer.clientHeight*.42;
    if(rect.left<viewport.left+15 || rect.right>viewport.left+viewer.clientWidth-15)
      viewer.scrollLeft+=rect.left+rect.width/2-viewport.left-viewer.clientWidth/2;
  }
  function paint(page,layer,rect,stale){
    const origin=page.getBoundingClientRect();
    box=document.createElement('div');
    box.className='medai-pdf-hit'+(stale?' medai-pdf-previous':'');
    box.setAttribute('aria-hidden','true');
    Object.assign(box.style,{
      top:100*(rect.top-origin.top-page.clientTop)/page.clientHeight+'%',
      left:100*(rect.left-origin.left-page.clientLeft)/page.clientWidth+'%',
      width:100*rect.width/page.clientWidth+'%',height:100*rect.height/page.clientHeight+'%'
    });
    page.append(box);
    // A replacement text layer (e.g. a new compile) invalidates the old rectangle.
    const observer=new MutationObserver(()=>{
      if(!layer.isConnected || !box?.isConnected || !layer.textContent) clear();
    });
    observer.observe(page,{childList:true,subtree:true});
    const dismiss=()=>clear();
    document.addEventListener('pointerdown',dismiss,true);
    document.addEventListener('keydown',dismiss,true);
    cleanup=()=>{
      observer.disconnect();
      document.removeEventListener('pointerdown',dismiss,true);
      document.removeEventListener('keydown',dismiss,true);
    };
  }
  async function locate(point){
    clear();
    const token=generation, rule=lookup(point);
    if(!rule || !allowed()) return '';
    const viewer=document.querySelector('.pdfjs-viewer-inner, [data-testid="pdfjs-viewer-inner"]');
    if(!viewer?.clientHeight || !viewer.clientWidth) return '请打开 Overleaf 的 PDF 预览';
    const page=viewer.querySelector('.pdfViewer .page[data-page-number="'+rule.page+'"]');
    if(!page?.clientHeight) return '请等待 PDF 载入后再点索引';
    const p=page.getBoundingClientRect(),v=viewer.getBoundingClientRect();
    if(p.top>=v.bottom || p.bottom<=v.top || !page.querySelector('.textLayer')){
      // Make the hinted PDF page visible so the native viewer can populate its text layer.
      viewer.scrollTop+=p.top-v.top;
    }
    for(let i=0;i<42;i++){
      await wait(i<4?40:90);
      if(token!==generation || !allowed() || !page.isConnected) return '';
      const layer=page.querySelector('.textLayer');
      if(!layer?.clientWidth || !layer.textContent) continue;
      const hit=readLayer(layer,rule);
      if(!hit) continue;
      const stale=rule.before!==rule.after && ['on','off'].includes(point.state) &&
        (point.state==='on')!==hit.changed;
      center(viewer,hit.rect);
      const aligned=readLayer(layer,rule);
      if(!aligned || aligned.changed!==hit.changed) continue;
      paint(page,layer,aligned.rect,stale);
      return 'PDF 第 '+rule.page+' 页'+(rule.approx?' · 上下文定位':'')+(stale?' · 待重新编译':'');
    }
    return 'PDF 未能唯一定位，请核对编译结果';
  }
  const api=Object.freeze({lookup,match,locate,clear});
  globalThis.AuditPDF=api;
  if(typeof module!=='undefined' && module.exports) module.exports=api;
})();
