/* Only contains a matching algorithm. Hints are supplied by the local build. */
(() => {
  "use strict";
  const targets = __PDF_HINTS__;

  function lookup(point) {
    if (!point || point.file !== "demo.tex" || !point.before || !point.after) return null;
    const line = Number(point.originalLine ?? point.line);
    const rules = targets.filter(r=>r.line===line &&
      (!r.source || point.before.includes(r.source)) &&
      (!r.replacement || point.after.includes(r.replacement)));
    if (rules.length!==1) return null;
    return {...rules[0],file:point.file,before:point.before,after:point.after,originalLine:line};
  }

  function fold(text) {
    return text.normalize("NFKC").toLowerCase()
      .replace(/[×✕⨯]/gu,"x").replace(/[−‐‑‒–—]/gu,"-")
      .replace(/[\s\u00ad\u200b-\u200f\u2060\ufeff\u0304\u0305]/gu,"");
  }

  function flatten(chunks) {
    let flat = "";
    const offsets = [];
    for (let i=0; i<chunks.length; i++) {
      let pos = 0;
      for (const ch of chunks[i]) {
        const normalized = fold(ch);
        for (let j=0; j<normalized.length; j++) offsets.push([i,pos,pos+ch.length]);
        flat += normalized;
        pos += ch.length;
      }
    }
    return {flat, offsets};
  }

  // Both rendered forms must be unambiguous. Do not infer an edit from a page number.
  function match(rule,chunks) {
    if (!rule || !Array.isArray(chunks) || !chunks.length) return null;
    const {flat,offsets}=flatten(chunks);
    let hit=null;
    for(const changed of [false,true]){
      const side=changed?rule.new:rule.old;
      const left=fold(side.left || ""), text=fold(side.target), right=fold(side.right || "");
      if(!text) return null;
      const needle=left+text+right;
      const at=flat.indexOf(needle);
      if(at===-1) continue;
      if(hit || flat.lastIndexOf(needle)!==at) return null;
      const a=offsets[at+left.length], b=offsets[at+left.length+text.length-1];
      hit={start:[a[0],a[1]],end:[b[0],b[2]],changed};
    }
    return hit;
  }
  globalThis.ShortPDF = Object.freeze({lookup,match});
  if (typeof module!=="undefined" && module.exports) module.exports=globalThis.ShortPDF;
})();
