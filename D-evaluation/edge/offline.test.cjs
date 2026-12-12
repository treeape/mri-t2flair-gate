"use strict";
const test=require("node:test");
const assert=require("node:assert/strict");
const vm=require("node:vm");
const {webcrypto}=require("node:crypto");
const {build}=require("./configure.cjs");
const hints=require("./hints.example.json");

// Synthetic strings only. No project, browser, server or model is contacted.
const before="Color: red. Size: small.", after="Color: blue. Size: large.";
const id="a".repeat(24);
const files=build(id,before,hints);
const url="https://cn.overleaf.com/project/"+id;
const plan={issues:[{id:"I",title:"样例",detail:"",evidence:"",todo:false,points:[
  {file:"demo.tex",line:1,role:"颜色",before:"red",after:"blue"},
  {file:"demo.tex",line:1,role:"尺寸",before:"small",after:"large"}
]}],files:{"demo.tex":{before,after}}};
const response=(phase)=>({phase,run:"fixture",status:"测试",elapsed:0,...(phase==="done"?{plan}:{})});

test("配置只绑定一个示例项目，脚本可解析，未带密钥和存储权限",()=>{
  const m=JSON.parse(files["manifest.json"]);
  assert.equal(m.version,"0.4.0");
  assert.ok(!m.key && !m.permissions);
  for(const group of m.content_scripts) {
    assert.deepEqual(group.matches,[url]);
    for(const name of group.js) assert.ok(files[name]);
  }
  for(const [name,text] of Object.entries(files)){
    assert.doesNotMatch(text,/__(?:PDF_HINTS|PROJECT_ID|BASELINE_HASH)__/);
    if(name.endsWith(".js")) new vm.Script(text,{filename:name});
  }
  assert.throws(()=>build("*",before));
  assert.throws(()=>build(id,""));
  assert.throws(()=>build(id,before,[{line:1,page:3}]));
});

test("合成的两页文字层可区别同行位置、恢复 UTF-16 选区并标记近似定位",()=>{
  const ctx=vm.createContext({});
  vm.runInContext(files["short.js"],ctx);
  const {lookup,match}=ctx.ShortPDF;
  const [a,b]=plan.issues[0].points.map(p=>lookup({...p,originalLine:1,line:8}));
  const hit=match(a,["🌟 Color: b","lue. Size: small."]);
  assert.deepEqual([...hit.start],[0,"🌟 Color: ".length]);
  assert.deepEqual([...hit.end],[1,3]);
  assert.ok(hit.changed);
  assert.equal(match(b,[before]).changed,false);
  assert.equal(match(b,[after,after]),null);
  const f=lookup({file:"demo.tex",line:3,before:"u+v",after:"v+u"});
  assert.ok(f.approx && match(f,["v + u (8)"]).changed);
  assert.equal(lookup({...plan.issues[0].points[0],file:"other.tex"}),null);
});

test("后台仅转发两个操作，拒绝错误窗口和附加参数",async()=>{
  let handler, sent=[];
  const runtime={id:"test",onMessage:{addListener:fn=>{handler=fn;}}};
  const ctx=vm.createContext({chrome:{runtime},AbortSignal,fetch:async(endpoint,options)=>{
    assert.equal(endpoint,"http://127.0.0.1:18743/");
    assert.equal(options.method,"POST");
    sent.push(options.body);
    return {ok:true,json:async()=>response(sent.length===1?"idle":"done")};
  }});
  vm.runInContext(files["worker.js"],ctx);
  const sender={id:runtime.id,frameId:0,tab:{id:1},url};
  for (const s of [{...sender,url:url+"x"},{...sender,frameId:1}]) {
    assert.equal(handler({action:"start"},s,()=>assert.fail()),false);
  }
  handler({action:"start",extra:true},sender,r=>assert.equal(r.phase,"error"));
  assert.equal(sent.length,0);
  const ask=action=>new Promise(resolve=>handler({action},sender,resolve));
  assert.equal((await ask("status")).plan,undefined);
  assert.ok((await ask("start")).plan);
  assert.deepEqual(sent,['{"action":"status"}','{"action":"start"}']);
});

async function simulate({drift=false,wrongBaseline=false}={}){
  let source=before, writes=0, act, current;
  const calls=[];
  const doc=new EventTarget();
  doc.addEventListener("medai:editor-request",e=>{
    const m=JSON.parse(e.detail);
    let result={text:source};
    if(m.type==="update" || m.type==="select"){
      assert.equal(m.expected,source);
      if(m.type==="update"){source=m.next;writes++;}
      result={ok:true};
    }
    doc.dispatchEvent(new CustomEvent("medai:editor-reply",{detail:JSON.stringify(result)}));
  });
  const runtime={sendMessage:async({action})=>{
    calls.push(action);
    if(action==="status") return response("idle");
    if(drift) source+=" local edit";
    const reply=structuredClone(response("done"));
    if(wrongBaseline) reply.plan.files["demo.tex"].before="other";
    return reply;
  }};
  const frame={};
  const ctx=vm.createContext({window:frame,top:frame,location:{href:url},document:doc,
    crypto:webcrypto,TextEncoder,CustomEvent,structuredClone,setInterval:()=>0,
    console:{warn:()=>{}},setTimeout:fn=>setImmediate(fn),chrome:{runtime},
    createAuditPanel:fn=>{act=fn;return {update:m=>{current=m;}};}});
  for(const name of ["patch.js","controller.js"])vm.runInContext(files[name],ctx);
  async function settle(){
    for(let i=0;i<150&&current?.busy;i++)await new Promise(r=>setTimeout(r,1));
    assert.equal(current?.busy,false);
  }
  await settle();
  assert.deepEqual(calls,["status"]);
  assert.equal(writes,0);
  act("start");await settle();
  assert.deepEqual(calls,["status","start"]);
  if(drift||wrongBaseline){
    assert.equal(writes,0);
    assert.equal(current.error,true);
    return;
  }
  assert.equal(writes,1);
  assert.equal(source.split("\n")[1],after);
  assert.ok(source.startsWith("% [原文 I.1 I.2] "));
  act("toggle","I.1");await settle();
  assert.equal(source.split("\n")[1],"Color: red. Size: large.");
  act("toggle","I.2");await settle();
  assert.equal(source,before);
}
test("模拟控制器按组写入，逐处撤回后恢复原文",()=>simulate());
test("模拟审校期间网页发生变化时禁止写入",()=>simulate({drift:true}));
test("模拟服务返回其他原稿时禁止写入",()=>simulate({wrongBaseline:true}));
