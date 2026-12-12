// Adapter for the visible Overleaf source editor. Never contacts a remote API.
(() => {
  "use strict";
  const allowed = () => window === top && location.origin === "https://cn.overleaf.com" &&
    location.pathname === "/project/__PROJECT_ID__";
  if (!allowed()) return;
  const views = new Set();
  let EditorView;
  window.addEventListener("UNSTABLE_editor:extensions", event => {
    const {CodeMirror: cm, extensions} = event.detail || {};
    if (!cm || !Array.isArray(extensions)) return;
    EditorView = cm.EditorView;
    if (cm.ViewPlugin?.fromClass) {
      extensions.push(cm.ViewPlugin.fromClass(class {
        constructor(view) {this.view = view;views.add(view);}
        destroy() {views.delete(this.view);}
      }));
    }
  });
  function activeView() {
    const panel=document.getElementById("ide-redesign-editor-panel") || document.querySelector("main");
    const candidates = [...(panel?.querySelectorAll(".cm-editor .cm-content") || [])]
      .filter(el => el.getBoundingClientRect().width > 0 && el.isContentEditable);
    if (candidates.length !== 1) return null;
    const node = candidates[0];
    const known = [...views].find(v => v.contentDOM === node);
    const view = known || EditorView?.findFromDOM?.(node) ||
      window.overleaf?.unstable?.editorView || node.cmView?.view || node.cmView?.rootView?.view ||
      window.overleaf?.unstable?.store?.get?.("editor.view");
    return view?.contentDOM === node && view.dom.isConnected && view.state?.doc && !view.state.readOnly ? view : null;
  }
  const validFile = s => s === "demo.tex";
  function selected(file) {
    const base=file.split("/").pop();
    const panel = document.getElementById("ide-redesign-editor-panel");
    const matches = el => {
      const walk=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);
      while(walk.nextNode()) if(walk.currentNode.nodeValue.replace(/[\u200e\u200f\u2066-\u2069]/g,'').trim()===base) return true;
      return el.getAttribute("aria-label")===base;
    };
    const tabs=[...(panel?.querySelectorAll('[role=tab][aria-selected=true]')||[])];
    return tabs.length===1 && matches(tabs[0]);
  }
  let held;
  function handle(action) {
    if (!allowed() || !validFile(action.file)) return {error:"项目或文件不匹配"};
    if (!selected(action.file)) return {error:"等待文件切换"};
    const view=activeView();
    if(!view) return {error:"请切换至 Overleaf 代码编辑器并刷新"};
    const text=view.state.doc.toString();
    if(action.type==="read") {
      held={view,file:action.file,doc:view.state.doc};
      return {text};
    }
    if(held?.view!==view || held?.file!==action.file || held?.doc!==view.state.doc || text!==action.expected)
      return {error:"文件内容已变化，已停止写入"};
    held=null;
    const target=action.type==="update"?action.next:text;
    if(typeof target!=="string" || !target.length || target.length>400000) return {error:"文件不符合演示范围"};
    const {from,to}=action;
    if(!Number.isInteger(from)||!Number.isInteger(to)||from<0||from>=to||to>target.length)
      return {error:"源码选区无效"};
    const spec={selection:{anchor:from,head:to},scrollIntoView:true};
    if(action.type==="update" && target!==text) {
      // A single transaction, preserving everything outside the affected range.
      let left=0,a=text.length,b=target.length;
      while(left<a && left<b && text[left]===target[left]) ++left;
      while(a>left && b>left && text[a-1]===target[b-1]) {--a;--b;}
      spec.changes={from:left,to:a,insert:target.slice(left,b)};
      spec.userEvent="input";
    } else if(action.type!=="select" && action.type!=="update") return {error:"操作无效"};
    view.dispatch(spec);
    view.focus();
    const range=view.state.selection.main;
    if(view.state.doc.toString()!==target || range.from!==from || range.to!==to)
      return {error:"编辑器未确认选区，请核对源码"};
    view.dom.setAttribute?.("data-medai-selected","true");
    const clear=()=>view.dom.removeAttribute?.("data-medai-selected");
    for(const event of ["pointerdown","keydown","beforeinput"]) view.dom.addEventListener?.(event,clear,{once:true});
    requestAnimationFrame(()=>{
      if(!view.dom.isConnected || view.state.selection.main.from!==from) return;
      const rect=view.coordsAtPos(from), box=view.scrollDOM.getBoundingClientRect();
      if(rect) view.scrollDOM.scrollTop += rect.top - box.top - box.height*0.42;
    });
    return {ok:true};
  }
  document.addEventListener("medai:editor-request", e=>{
    let msg,answer;
    try {
      msg=JSON.parse(e.detail);
      answer=handle(msg);
    } catch {answer={error:"编辑器不可用，请核实当前文件"};}
    document.dispatchEvent(new CustomEvent("medai:editor-reply", {detail:JSON.stringify(answer)}));
  });
})();
