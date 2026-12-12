(() => {
  "use strict";
  const URL = "https://cn.overleaf.com/project/__PROJECT_ID__";
  const here = () => window===top && (location.href===URL || location.href===URL+'#');
  if(!here()) return;
  const core=globalThis.AuditPatch, pdf=globalThis.AuditPDF;
  const demoHash="__BASELINE_HASH__";
  const allowedFile=file=>file==="demo.tex";
  const wait=ms=>new Promise(resolve=>setTimeout(resolve,ms));
  const assert=(ok,why)=>{if(!ok) throw Error(why);};
  const norm=s=>s.replace(/\r\n?/g,"\n").replace(/^\uFEFF/,"");
  const base=file=>file.split("/").pop();
  const sha=async text=>Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",new TextEncoder().encode(text))),n=>n.toString(16).padStart(2,'0')).join('');
  function readCommand(data){
    assert(here(),"已离开演示项目");
    let response;
    const receive=e=>{response=JSON.parse(e.detail);};
    document.addEventListener("medai:editor-reply",receive,{once:true});
    try {document.dispatchEvent(new CustomEvent("medai:editor-request",{detail:JSON.stringify(data)}));}
    finally {document.removeEventListener("medai:editor-reply",receive);}
    return response || {error:"请刷新网页以连接编辑器"};
  }
  async function switchTo(file){
    assert(here() && allowedFile(file),"演示范围以外的文件");
    const result=readCommand({type:'read',file});
    assert(typeof result.text==='string',result.error || "请打开 demo.tex 代码编辑器");
    return result.text;
  }
  let grouped=[],plan,mode='ready',busy=false,button='',status='',activeKey='',error=false;
  let points=new Map(), run="";
  const panel=createAuditPanel((action,key)=>{if(!busy) task(()=>action==="start"?start():visit(key,action==="toggle"));});
  let freshStart=false;
  const show=()=>panel.update({issues:grouped,busy,button,status,error,activeKey,mode,freshStart,run});
  const info=s=>{status=s;show();};
  function summary() {
    const list=[...points.values()].filter(p=>p.before!==p.after);
    const changed=list.filter(p=>p.state==='on').length;
    const unknown=list.some(p=>p.state==='unknown');
    if(unknown) return "部分位置待核对，请点击索引";
    return "已修订 "+changed+" / "+list.length+" 处"+(grouped.some(g=>g.todo)?" · 另有作者待办":"");
  }
  async function task(action){
    if(busy) return;
    busy=true;error=false;show();
    try {await action();}
    catch(e){error=true;status=e.message || "操作未完成，请核对网页";console.warn("论文审校",status);}
    finally {busy=false;show();}
  }
  const forFile=file=>[...points.values()].filter(p=>p.file===file && p.before!==p.after);
  const allKeys=file=>forFile(file).map(p=>p.key);
  function track(file,text) {
    let ids=core.detect(plan,file,text);
    if(ids==="clean") ids=allKeys(file);
    for(const p of points.values()) if(p.file===file){
      p.state=ids===null?"unknown":ids.includes(p.key)?"on":"off";
      if(ids!==null) p.line=core.locate(plan,sourcePoint(p),text).line;
    }
    return ids;
  }
  const sourcePoint=point=>({...point,line:point.originalLine});
  async function bind(data){
    const files={}, rows=[], lookup=new Map(), view=structuredClone(data.issues);
    for(const [file,pair] of Object.entries(data.files)){
      assert(allowedFile(file) && typeof pair.before==='string' && typeof pair.after==='string' && await sha(norm(pair.before))===demoHash,
        "审校基线不匹配，已停止");
      files[file]={before:norm(pair.before),after:norm(pair.after)};
    }
    for(const issue of view){
      assert(typeof issue.todo==="boolean" && Array.isArray(issue.points) && issue.points.length,"审校条目缺少定位点");
      assert(/^[\p{L}\p{N}_-]{1,32}$/u.test(issue.id),"审校编号无效");
      issue.points.forEach((point,i)=>{
        const id=issue.id+(issue.points.length>1?'.'+(i+1):'');
        assert(Object.hasOwn(files,point.file) && !lookup.has(id) && (issue.todo === (point.before===point.after)),"定位记录不完整");
        Object.assign(point,{key:id,originalLine:point.line,state:'unknown'});
        lookup.set(id,point);
        rows.push({id,todo:issue.todo,points:[sourcePoint(point)]});
      });
    }
    const candidate={files,issues:rows};
    for(const [name,pair] of Object.entries(files)){
      const ids=rows.filter(row=>!row.todo && row.points[0].file===name).map(r=>r.id);
      const full=core.render(candidate,name,ids);
      assert(full.split('\n').filter(l=>!l.startsWith('% [原文 ')).join('\n')===pair.after,"修改计划存在未说明的差异");
      for(const row of rows) if(row.points[0].file===name) core.locate(candidate,row.points[0],full);
    }
    plan=candidate;grouped=view;points=lookup;activeKey='';
  }
  const note=track;
  async function dispatch(point,text,next) {
    const file=point.file;
    const loc=core.locate(plan,sourcePoint(point),next);
    const latest=readCommand({type:'read',file});
    assert(latest.text===text,"源码刚发生变动，未写入");
    const result=readCommand({type:text===next?'select':'update',file,expected:text,next,...loc});
    assert(result.ok,result.error || "未确认网页选区");
    activeKey=point.key;
    if(text!==next){
      await wait(420);
      const check=readCommand({type:'read',file});
      if(check.text!==next){
        forFile(file).forEach(p=>p.state="unknown");
        throw Error("写后核对未通过，请检查 "+base(file));
      }
    }
    note(file,next);

  }
  async function visit(key,toggle){
    pdf?.clear();
    const point=points.get(key);
    assert(point,"未找到该位置");
    const file=point.file,shown=point.state;
    info("正在定位 "+base(file));
    const text=await switchTo(file);
    const ids=note(file,text);
    if(!toggle){
      await dispatch(point,text,text);
      if(ids===null){info("版本有变化，仅定位可识别的原文");return;}
      let message='';
      try {message=await pdf?.locate(point);}
      catch {message='请核对 PDF 预览';}
      info(summary()+(message?' · '+message:''));
      return;
    }
    assert(ids!==null,"检测到其他编辑，已保留网页原文");
    assert(point.state===shown,"网页状态已更新，请核对圆点");
    const keep=new Set(ids);
    if(keep.has(key)) keep.delete(key);else keep.add(key);
    await dispatch(point,text,core.render(plan,file,[...keep]));
    info(summary());
  }
  async function apply(){
    const files=Object.keys(plan.files).filter(f=>allKeys(f).length);
    if(!files.length) {button="";info("无需修改正文"+(grouped.length?" · 请查看作者待办":""));return;}
    for(const file of files){
      const list=forFile(file);
      info("自动修订 · "+base(file));
      const text=await switchTo(file);
      const ids=note(file,text);
      assert(ids!==null,"已停止，"+base(file)+" 与原稿不一致");
      let before=text;
      const applied=new Set(ids);
      // Commit related changes together. Each next transaction verifies the preceding
      // version so other edits during the review cannot silently be overwritten.
      const batches=grouped.filter(g=>!g.todo).map(g=>g.points.filter(p=>p.file===file && !applied.has(p.key)))
        .filter(batch=>batch.length).sort((a,b)=>a[0].originalLine-b[0].originalLine);
      for(const batch of batches){
        assert(!document.hidden && here(),"审校页已切换，停止写入");
        for(const p of batch) applied.add(p.key);
        const next=core.render(plan,file,[...applied]);
        await dispatch(batch[0],before,next);
        before=next;
        info("自动修订 · "+applied.size+" / "+list.length+" 处");
        await wait(690);
      }
    }
    button="";
    info(summary()+" · 可在网页重新编译");
  }
  async function call(action){
    try{return await chrome.runtime.sendMessage({action}) || {phase:'error',status:"审校服务未连接"};}
    catch {return {phase:'error',status:"审校服务未连接"};}
  }
  async function review(reply,observeOnly=false){
    run=reply.run || "";freshStart=false;
    button="";mode='ready';grouped=[];activeKey='';
    while(reply.phase==='running'){
      info(reply.status.replace(/。$/,"")+' · '+Math.floor(reply.elapsed)+' 秒');
      await wait(1250);
      reply=await call("status");
    }
    if(reply.phase!=='done'){
      button="查看本次运行状态";
      throw Error(reply.status || "审校未完成");
    }
    assert(here(),"已离开指定演示项目");
    await bind(reply.plan);run=reply.run;mode='live';
    if(observeOnly){
      if(!allKeys("demo.tex").length){info("审校完成，无自动修改");return;}
      const ids=note("demo.tex",await switchTo("demo.tex"));
      if(ids!==null && [...points.values()].some(p=>p.before!==p.after && p.state==="off")){
        button="应用本轮自动修订";
      }
      info(summary());
      return;
    }

    await apply();
  }
  async function start(){
    if(button==="应用本轮自动修订") return apply();
    const checking=button==="查看本次运行状态";
    if(!checking){
      const current=readCommand({type:"read",file:"demo.tex"});
      assert(typeof current.text==="string" && await sha(current.text)===demoHash,"请选中未修改的 demo.tex 原稿");
    }
    info(checking?"正在核对运行状态":"请求本地服务审校原稿");
    await review(await call(checking?"status":"start"),checking);
  }
  async function boot(){
    const response=await call("status");
    if(response.phase==="done") return review(response,true);
    if(response.phase==="running"){
      button="查看本次运行状态";
      info("本次审校已启动，可查看进度");
      return;
    }
    if(response.phase!=="idle") throw Error(response.status || "请启动本地审校服务");
    freshStart=true;
    info("正在核对当前网页原稿");
    let current;
    for(let i=0;i<60;i++) {
      current=readCommand({type:"read",file:"demo.tex"});
      if(current.text) break;
      await wait(150);
    }
    assert(typeof current.text==="string" && await sha(current.text)===demoHash,
      "请核对 demo.tex 文件和基线，选中原稿后刷新网页");
    button="开始审校并自动修订";
    info("网页原稿与所选基线一致");
  }
  const guard=setInterval(()=>{if(!here()){clearInterval(guard);pdf?.clear();panel.destroy();}},700);
  task(boot);
})();
