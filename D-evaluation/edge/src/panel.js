(() => {
  "use strict";

  const width = "clamp(310px, 26vw, 420px)";
  const css = `
    :host {
      all: initial;
      position: fixed;
      inset: 0 0 0 auto;
      z-index: 2147483000;
      width: ${width};
      color-scheme: light;
      color: #1c322f;
      font: 14px/1.5 "Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif;
      text-align: left;
      -webkit-font-smoothing: antialiased;
      --green: #10634e;
      --muted: #5c706b;
      --line: #dfe8e4;
      --space: clamp(16px, 1.45vw, 23px);
    }
    :host([data-folded]) { width: 0; }
    *, *::before, *::after { box-sizing: border-box; }
    [hidden], :host([data-folded]) .panel { display: none !important; }
    :host(:not([data-folded])) .reopen { display: none; }
    button, summary {
      font: inherit;
      color: inherit;
      padding: 0;
      border: 0;
      background: transparent;
      cursor: pointer;
      text-align: inherit;
    }
    button:disabled { cursor: default; }
    button:focus-visible, summary:focus-visible {
      outline: 2px solid #259273;
      outline-offset: 2px;
      border-radius: 4px;
    }
    svg { display: block; flex: none; }
    .panel {
      height: 100%;
      display: flex;
      flex-direction: column;
      background: #fff;
      border-left: 1px solid #cedbd5;
    }
    header {
      flex: 0 0 auto;
      border-bottom: 1px solid var(--line);
      padding: 17px var(--space) 14px;
    }
    .heading, .meta, .status, .point, .foot, .diff, .start, .icon, .reopen {
      display: flex;
      align-items: center;
    }
    h2 { font-size: 19px; letter-spacing: .035em; line-height: 1.4; margin: 0; font-weight: 650; }
    .icon, .reopen {
      justify-content: center;
      color: var(--muted);
      width: 30px;
      height: 30px;
      border-radius: 6px;
      margin: 0 -5px 0 auto;
    }
    .icon:hover, .reopen:hover { background: #eaf5f0; color: var(--green); }
    .reopen {
      position: absolute;
      top: 42%;
      right: 0;
      width: 31px;
      height: 43px;
      margin: 0;
      background: white;
      border: 1px solid #c6d7d0;
      border-right: 0;
      border-radius: 8px 0 0 8px;
      color: var(--green);
      box-shadow: 0 2px 8px #183b3020;
    }
    .meta { color: var(--muted); font-size: 13px; margin-top: 3px; }

    .status {
      margin-top: 10px;
      gap: 8px;
      font-size: 13px;
      color: var(--green);
      overflow-wrap: anywhere;
      max-height: 21vh;
      overflow-y: auto;
    }
    .status::before {
      content: "";
      flex: none;
      width: 6px;
      height: 6px;
      border-radius: 50%;
      background: currentColor;
    }
    .status.error { color: #a43b3a; }
    .status.working::before {
      width: 12px;
      height: 12px;
      background: transparent;
      border: 2px solid #c9dfd7;
      border-top-color: currentColor;
      animation: spin .8s linear infinite;
    }
    @keyframes spin { to { transform: rotate(360deg); } }
    @media (prefers-reduced-motion: reduce) { .status.working::before { animation: none; } }
    .start {
      background: var(--green);
      color: white;
      border-radius: 7px;
      padding: 9px 14px;
      margin-top: 13px;
      font-weight: 600;
      width: 100%;
      justify-content: center;
    }
    .start:hover:enabled { background: #084c3d; }
    .start:disabled { background: #748c83; }
    .list { min-height: 0; overflow: auto; overscroll-behavior: contain; scrollbar-width: thin; scrollbar-color: #ccd9d4 transparent; }
    article { padding: 15px var(--space) 13px; border-bottom: 1px solid var(--line); }
    .title { display: block; font-size: 15px; line-height: 1.55; font-weight: 600; overflow-wrap: anywhere; }
    .title:enabled:hover { color: var(--green); }
    .diff { flex-wrap: wrap; gap: 6px; margin: 8px 0 5px; font: 14px/1.65 Consolas, "Microsoft YaHei", monospace; }
    .diff svg { color: #778983; }
    del, ins { text-decoration: none; padding: 0 5px; border-radius: 4px; overflow-wrap: anywhere; }
    del { background: #fcf0ee; color: #a13935; }
    ins { background: #e3f5eb; color: #086142; }
    .point {
      margin: 0 -6px;
      padding: 0 1px 0 6px;
      gap: 4px;
      min-height: 29px;
      border-radius: 5px;
    }
    .point.active { background: #edf6f2; box-shadow: inset 2px 0 #258065; }
    .location {
      font: 13px/1.5 Consolas, "SFMono-Regular", monospace;
      color: var(--green);
      overflow-wrap: anywhere;
      padding: 4px 0;
      min-width: 0;
    }
    .location:hover:enabled { text-decoration: underline; text-underline-offset: 3px; }
    .toggle {
      display: grid;
      flex: 0 0 29px;
      height: 29px;
      place-items: center;
      margin-left: auto;
      color: var(--green);
    }
    .circle {
      display: grid;
      place-items: center;
      width: 17px;
      height: 17px;
      border: 1.6px solid currentColor;
      border-radius: 50%;
    }
    .toggle[data-state="on"] .circle { background: var(--green); border-color: var(--green); color: white; }
    .toggle:not([data-state="on"]) svg { display: none; }
    .toggle[data-state="unknown"] .circle { color: #94a19d; background: #f3f5f4; }
    .toggle[data-state="unknown"] .circle::before { content: ""; width: 7px; height: 1px; background: currentColor; }
    .toggle:hover:enabled .circle { box-shadow: 0 0 0 4px #d0e9de; }
    .foot { margin-top: 5px; align-items: baseline; gap: 8px; }
    details { flex: 1; min-width: 0; }
    summary { color: var(--muted); display: inline-flex; align-items: center; gap: 3px; font-size: 12px; list-style: none; }
    summary::-webkit-details-marker { display: none; }
    summary:hover { color: var(--green); }
    details[open] summary svg { transform: rotate(90deg); }
    p { margin: 5px 0 0; color: #405651; font-size: 13px; line-height: 1.65; overflow-wrap: anywhere; }
    .badge { flex: none; color: #856029; font-size: 12px; margin-left: auto; }
    .inputs { overflow-y:auto; padding:0 var(--space) 14px; font-size:14px; }
    .inputs h3 { margin:18px 0 8px; font-size:15px; color:#163f34; font-weight:600; }
    .inputs pre { margin:0; color:#4f6662; font:13px/1.58 Consolas,"Microsoft YaHei UI",monospace; white-space:pre-wrap; }
    .inputs .names { border-left:2px solid #b7dbcf; padding-left:12px; }
    .inputs .record { margin-top:16px; color:#14715c; }
    :host([data-short]) header {padding:14px 17px 11px}
    :host([data-short]) .status {margin-top:7px;font-size:13px}
    :host([data-short]) article {padding:8px 15px 7px 16px;position:relative}
    :host([data-short]) .title {font-size:14px;max-width:calc(100% - 43px);line-height:1.45;margin-bottom:4px}
    :host([data-short]) .foot {margin:0;display:block}
    :host([data-short]) summary {position:absolute;right:13px;top:9px;font-size:12px}
    :host([data-short]) .point {margin:0 -5px;min-height:29px;gap:1px}
    :host([data-short]) .location {display:flex;align-items:center;gap:5px;flex:1;overflow:hidden;padding:3px 0;font-size:13px}
    .line-no {flex:none;width:33px;font-size:12px;color:#59716b}
    .brief {flex:1;display:flex;align-items:center;gap:4px;overflow:hidden;min-width:0}
    .brief del,.brief ins {min-width:0;white-space:nowrap;text-overflow:ellipsis;overflow:hidden;font-size:13px}
    .role-label {font:13px/1.5 'Microsoft YaHei UI',sans-serif;color:#145c4c;white-space:nowrap;text-overflow:ellipsis;overflow:hidden}
    .context {font:14px/1.85 'Microsoft YaHei UI',sans-serif;color:#405651;margin:4px 0 13px}
    .short-input {font:15px/1.7 'Microsoft YaHei UI',sans-serif;padding:13px 0;border-bottom:1px solid var(--line)}
    .short-input b {display:block;color:var(--green);font-size:14px}
    .short-input span {font-size:13px;color:var(--muted)}
    :host([data-short]) .toggle {height:27px;flex-basis:27px}
    :host([data-short]) .circle {width:16px;height:16px}
    :host([data-short]) .record {font-size:12px}
    :host([data-short]) .badge {display:block;margin:3px 0 0 38px}
    :host([data-short]) .diff {font-size:12px}
    @media (min-width: 1400px) {
      .title { font-size: 16px; }
      .location, p, .status { font-size: 14px; }
      summary, .badge { font-size: 13px; }
      .diff { font-size: 15px; }
    }
  `;

  function el(tag, cls, value) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (value != null) node.textContent = value;
    return node;
  }

  function icon(path, size) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    for (const [attr, value] of Object.entries({
      "aria-hidden": "true", viewBox: "0 0 24 24", width: size, height: size,
      fill: "none", stroke: "currentColor", "stroke-width": 2,
      "stroke-linecap": "round", "stroke-linejoin": "round"
    })) svg.setAttribute(attr, value);
    const line = document.createElementNS(ns, "path");
    line.setAttribute("d", path);
    svg.append(line);
    return svg;
  }

  function label(node, value) {
    node.title = value;
    node.setAttribute("aria-label", value);
  }

  function button(cls, title, fn) {
    const b = el("button", cls);
    b.type = "button";
    if (title) label(b, title);
    b.addEventListener("click", fn);
    return b;
  }

  globalThis.createAuditPanel = function createAuditPanel(callback) {
    const host = el("aside");
    host.setAttribute("aria-label", "论文审校");
    const shadow = host.attachShadow({ mode: "closed" });
    const page = document.documentElement;
    const panel = el("div", "panel");
    const header = el("header");
    const heading = el("div", "heading");

    const meta = el("div", "meta", "Overleaf · 本地审校服务");
    const status = el("div", "status");
    const list = el("div", "list");
    const inputs = el("div","inputs");
    const rec=el("pre","record");
    const start = button("start", "", () => act("start"));
    const collapse = button("icon", "收起审校栏", () => fold(true));
    const reopen = button("reopen", "展开论文审校", () => fold(false));
    let savedWidth, appliedWidth, destroyed = false, busy = false;
    let signature = "", scroll = 0;
    let previousKey='';
    function showShortInputs(){
      function inputItem(name,body,caption){
        const item=el("div","short-input");
        item.append(el("b","",name),el("div","",body),el("span","",caption));
        return item;
      }
      inputs.replaceChildren(
        inputItem("稿件","demo.tex","仅限当前配置的测试副本"),
        inputItem("来源","本地审校服务","启动后会自动将通过检查的修订写入网页"),rec);
    }
    function pair(point){
      let a=point.before,b=point.after;
      const x=a.match(/\d+\.\d+/g),y=b.match(/\d+\.\d+/g);
      if(x?.length===1&&y?.length===1&&x[0]!==y[0]&&a.replace(x[0],'')===b.replace(y[0],''))return [x[0],y[0]];
      const simplify=s=>s.replaceAll('\\times','×').replaceAll('\\%','%').replaceAll('$','')
        .replace(/\\(?:cite|ref|eqref)\{([^}]+)\}/g,'$1').replaceAll('\\bar ','')
        .replace(/\\sum_\{(.*?)\}\^\{N\}/g,'Σ $1…N').replace(/\\frac\{(F_[A-Z])\}\{(F_[A-Z])\}/g,'$1/$2')
        .replace(/\\mathrm\{mm\}\^([23])/g,(_,power)=>power==='2'?'mm²':'mm³').replaceAll('\\,',' ')
        .replace(/^shape /,'').replace(/^Equation~/,'').replace(/ gives$/,'').replace(/^\\/,'');
      return [simplify(a),simplify(b)];
    }
    const openIssues = new Set();
    const rows = [];
    const groups = [];

    function resize(expand) {
      if (expand) {
        savedWidth = [page.style.getPropertyValue("width"), page.style.getPropertyPriority("width")];
        page.style.setProperty("width", `calc(100% - ${width})`, "important");
        appliedWidth = page.style.getPropertyValue("width");
      } else if (savedWidth) {
        if (page.style.getPropertyValue("width") === appliedWidth) {
          page.style.setProperty("width", ...savedWidth);
        }
        savedWidth = null;
      }
      window.dispatchEvent(new Event("resize"));
    }

    function fold(value) {
      if (destroyed || host.hasAttribute("data-folded") === value) return;
      if (value) scroll = list.scrollTop;
      host.toggleAttribute("data-folded", value);
      resize(!value);
      if (!value) list.scrollTop = scroll;
      (value ? reopen : collapse).focus({ preventScroll: true });
    }

    function act(action, key) {
      if (!busy && !destroyed) callback(action, key);
    }

    function build(issues) {
      rows.length = groups.length = 0;
      const items = document.createDocumentFragment();
      for (const [i, issue] of issues.entries()) {
        const article = el("article");
        const points = issue.points || [];
        const title = button("title", "", () => act("locate", points[0]?.key));
        title.textContent = issue.title;
        article.append(title);
        for (const [j, point] of points.entries()) {
          const row = el("div", "point");
          const index = `${point.file}:${point.line}`;
          const target = globalThis.AuditPDF?.lookup(point) ? "定位源码与 PDF" : "定位"+(point.role || "原文");
          const location = button("location", `${target} · ${index}`, () => act("locate", point.key));
          {
            location.removeAttribute('title');
            location.setAttribute('aria-label',target+' · '+index+' · '+point.role+' · '+point.key);
            const [a,b]=pair(point),brief=el('span','brief');
            if(!issue.todo && a.length+b.length<32 && a!==b){
              brief.append(el('del','',a),icon("M4 12h16m-6-6 6 6-6 6",13),el('ins','',b));
            }else brief.append(el('span','role-label',point.role));
            location.append(el('span','line-no','L'+point.line),brief);
          }
          row.append(location);
          let toggle;
          if (!issue.todo) {
            toggle = button("toggle", "", () => act("toggle", point.key));
            const circle = el("span", "circle");
            circle.append(icon("m5 12 4 4L19 6", 13));
            toggle.append(circle);
            row.append(toggle);
          }
          rows.push({ i, j, row, location, toggle, index });
          article.append(row);
        }
        const foot = el("div", "foot");
        if (issue.evidence || issue.detail) {
          const details = el("details");
          const summary = el("summary");
          summary.append(icon("m9 6 6 6-6 6", 13), "依据");
          summary.setAttribute("aria-label","依据 · "+issue.id);
          details.append(summary);
          for (const text of [issue.detail, issue.evidence]) if (text) details.append(el("p", "", text));
          if(!issue.todo) for(const point of points){
            const diff=el('div','diff');
            diff.append(el('del','',point.before),icon("M4 12h16m-6-6 6 6-6 6",13),el('ins','',point.after));
            details.append(diff);
          }
          details.open = openIssues.has(issue.id);
          details.addEventListener("toggle", () => {
            if (!details.isConnected) return;
            if (details.open) openIssues.add(issue.id);
            else openIssues.delete(issue.id);
          });
          foot.append(details);
        }
        const badge = el("span", "badge");
        foot.append(badge);
        article.append(foot);
        groups.push({ title, badge });
        items.append(article);
      }
      list.replaceChildren(items);
    }

    function update(model) {
      if (destroyed) return;
      const issues = model.issues || [];
      const expanded = !host.hasAttribute("data-folded");
      if (expanded) scroll = list.scrollTop;
      busy = Boolean(model.busy);
      list.setAttribute("aria-busy", String(busy));

      const inputView=!!model.freshStart || model.mode==="ready";
      inputs.hidden=!inputView;
      list.hidden=inputView;
      rec.textContent=model.run ? "本次审校  "+model.run.slice(0,8) : "";
      status.classList.toggle("working", busy);
      status.classList.toggle("error", Boolean(model.error));
      status.hidden = !model.status;
      if (status.textContent !== (model.status || "")) status.textContent = model.status || "";
      start.hidden = !model.button;
      start.disabled = busy;
      start.textContent = model.button || "";

      // Retain the controls, focus and open evidence while only the editor state changes.
      const next = JSON.stringify(issues, (key, value) => key === "state" ? undefined : value);
      if (signature !== next) {
        build(issues);
        signature = next;
      }
      groups.forEach(({ title, badge }, i) => {
        const { todo, points = [] } = issues[i];
        title.disabled = busy || !points[0]?.key;
        const partial = points.some(p => p.state === "on") && points.some(p => p.state === "off");
        badge.hidden = !todo && !partial;
        badge.textContent = todo ? "待作者核实" : partial ? "部分撤回" : "";
      });
      for (const { i, j, row, location, toggle, index } of rows) {
        const point = issues[i].points[j];
        const active = Boolean(point.key) && point.key === model.activeKey;
        row.classList.toggle("active", active);
        location.setAttribute("aria-current", String(active));
        location.disabled = busy || !point.key;
        if (!toggle) continue;
        const state = ["on", "off"].includes(point.state) ? point.state : "unknown";
        toggle.dataset.state = state;
        toggle.disabled = busy || !point.key || state === "unknown";
        const hint = { on: "撤回此处修改", off: "重做此处修改", unknown: "此处状态待核对" }[state];
        label(toggle, `${hint} · ${index}`);
        {toggle.removeAttribute('title');toggle.setAttribute("aria-label",hint+" · "+index+" · "+point.key);}
      }
      if (expanded) list.scrollTop = scroll;
      if(expanded&&previousKey!==model.activeKey){
        previousKey=model.activeKey;
        const active=list.querySelector(".point.active");
        if(active) {
          const r=active.getBoundingClientRect(),v=list.getBoundingClientRect();
          if(r.top<v.top+32||r.bottom>v.bottom-10)list.scrollTop+=r.top-v.top-v.height*.52;
          scroll=list.scrollTop;
        }
      }
    }

    function destroy() {
      if (destroyed) return;
      destroyed = true;
      host.remove();
      if (savedWidth) resize(false);
    }

    collapse.append(icon("M4 4h16v16H4zM14 4v16M8 9l3 3-3 3", 19));
    reopen.append(icon("M4 4h16v16H4zM14 4v16M11 9l-3 3 3 3", 19));
    heading.append(el("h2", "", "论文审校"), collapse);
    status.setAttribute("role", "status");
    header.append(heading, meta, status, start);
    panel.append(header, inputs, list);
    shadow.append(el("style", "", css), panel, reopen);
    for (const type of ["keydown", "keyup", "click", "pointerdown", "mousedown"]) {
      shadow.addEventListener(type, e => e.stopPropagation());
    }
    host.setAttribute("data-short","");
    showShortInputs();
    update({});
    page.append(host);
    resize(true);
    return { update, destroy };
  };
})();
