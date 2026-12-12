"use strict";
const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const assets=["manifest.json","controller.js","editor.js","panel.js","patch.js",
  "pdf.js","selection.css","short.js","worker.js"];

function build(id,source,hints=[]) {
  if (!/^[a-f0-9]{24}$/.test(id)) throw Error("请填写 24 位小写十六进制项目标识");
  const normalized=source.replace(/\r\n?/g,"\n").replace(/^\uFEFF/,"");
  if (!normalized.trim() || normalized.length>400000 || /^% \[原文 /m.test(normalized)) {
    throw Error("原稿为空、过长或含保留的原文标记");
  }
  if(!Array.isArray(hints)) throw Error("PDF 提示须为数组");
  for(const hint of hints) {
    if(!Number.isInteger(hint.line)||hint.line<1||![1,2].includes(hint.page)||
       !["source","replacement"].every(k=>hint[k]===undefined||typeof hint[k]==="string")||
       !(hint.approx===undefined||typeof hint.approx==="boolean")) throw Error("请核对提示的行、页和选项");
    for(const side of [hint.old,hint.new]){
      if(typeof side?.target!=="string" || !side.target.trim() ||
         !["left","right"].every(k=>side[k]===undefined||typeof side[k]==="string")){
        throw Error("每个提示应提供原稿、修订稿的显示文本与可选上下文");
      }
    }
  }
  const hash=crypto.createHash("sha256").update(normalized,"utf8").digest("hex");
  const files={};
  for (const name of assets) {
    const template=fs.readFileSync(path.join(__dirname,"src",name),"utf8");
    files[name]=template.replaceAll("__PROJECT_ID__",id)
      .replaceAll("__BASELINE_HASH__",hash)
      .replace("__PDF_HINTS__",()=>JSON.stringify(hints));
  }
  return files;
}

if (require.main===module) {
  try {
    const [id,file,hintFile,...extras]=process.argv.slice(2);
    if(!id||!file||path.basename(file)!=="demo.tex"||extras.length) {
      throw Error("用法 node configure.cjs <项目标识> <demo.tex 路径> [提示 JSON 路径]");
    }
    const hints=hintFile ? JSON.parse(fs.readFileSync(hintFile,"utf8").replace(/^\uFEFF/,"")) : [];
    const source=new TextDecoder("utf-8",{fatal:true}).decode(fs.readFileSync(file));
    const files=build(id,source,hints);
    const root=path.join(__dirname,".local");
    fs.mkdirSync(root,{recursive:true});
    const dest=fs.mkdtempSync(path.join(root,"edge-"));
    for(const [name,body] of Object.entries(files)) fs.writeFileSync(path.join(dest,name),body,{flag:"wx"});
    console.log("本地加载目录",path.relative(__dirname,dest));
    console.log("此目录含私有配置，请勿随源码分发。");
  } catch(e) { console.error(e.message); process.exitCode=1; }
}
module.exports={build};
