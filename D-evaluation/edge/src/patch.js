(() => {
  'use strict';

  const prefix = '% [原文 ';
  const fail = message => { throw new Error(message); };

  // In ordinary TeX a percent sign starts a comment unless escaped by an odd
  // number of backslashes. Keep offsets in UTF-16, as used by JavaScript.
  function body(line) {
    let escaped = false;
    for (let i = 0; i < line.length; i++) {
      if (!escaped && line[i] === '%') return line.slice(0, i);
      escaped = line[i] === '\\' && !escaped;
    }
    return line;
  }

  function prepare(plan, file) {
    const entry = plan.files[file];
    if (typeof entry?.before !== 'string' || entry.before.includes('\r')) {
      fail('文件缺失或换行格式异常：' + file);
    }
    const rows = entry.before.split('\n').map(raw => ({ raw, edits: [] }));
    const ids = new Set();
    for (const issue of plan.issues) {
      if (issue.todo) continue;
      for (const p of issue.points || []) {
        if (p.file !== file) continue;
        const row = rows[p.line - 1];
        if (!row || !Number.isInteger(p.line) || !issue.id || /[\s\[\]%]/.test(issue.id) ||
            typeof p.before !== 'string' || !p.before || typeof p.after !== 'string' ||
            p.before === p.after || /[\r\n]/.test(p.before + p.after)) {
          fail('无效的单行修订：' + issue.id);
        }
        const active = body(row.raw);
        const at = active.indexOf(p.before);
        if (at < 0 || active.lastIndexOf(p.before) !== at) {
          fail('原文位置不唯一或不在正文中：' + file + ':' + p.line);
        }
        ids.add(issue.id);
        row.edits.push({ id: issue.id, at, end: at + p.before.length, point: p });
      }
    }
    for (const row of rows) {
      row.edits.sort((a, b) => a.at - b.at);
      if (row.edits.some((edit, i, all) => i > 0 && edit.at < all[i - 1].end)) {
        fail('同一行的修订范围重叠：' + file);
      }
    }
    return { entry, rows, ids: [...ids] };
  }

  // Always rebuild from the immutable baseline. Every position is relative
  // to the original line, including when a preceding replacement grew.
  function compose(spec, selected, annotate, target) {
    const lines = [];
    let position = null;
    for (const { raw, edits } of spec.rows) {
      const active = new Set(edits.filter(e => selected.has(e.id)).map(e => e.id));
      if (annotate && active.size) {
        lines.push(prefix + spec.ids.filter(id => active.has(id)).join(' ') + '] ' + raw);
      }
      let result = '', cursor = 0;
      for (const { id, at, end, point } of edits) {
        result += raw.slice(cursor, at);
        const value = selected.has(id) ? point.after : point.before;
        if (target && target.line === point.line && target.before === point.before &&
            target.after === point.after) {
          if (!value) fail('修订后没有可定位的文字');
          position = { index: lines.length, column: result.length, length: value.length };
        }
        result += value;
        cursor = end;
      }
      result += raw.slice(cursor);
      if (active.size && result.slice(body(result).length) !== raw.slice(body(raw).length)) {
        fail('修订改变了 LaTeX 注释边界');
      }
      lines.push(result);
    }
    return { text: lines.join('\n'), position };
  }

  function render(plan, file, ids) {
    return compose(prepare(plan, file), new Set(ids), true).text;
  }

  function identify(spec, text) {
    if (typeof text !== 'string') return null;
    if (text === spec.entry.before) return [];
    if (text === spec.entry.after) return 'clean';
    const lines = text.split('\n');
    const seen = new Set();
    let i = 0;
    for (const { raw, edits } of spec.rows) {
      if (i >= lines.length) return null;
      if (edits.length && lines[i] !== raw && lines[i].startsWith(prefix)) {
        const end = lines[i].indexOf('] ', prefix.length);
        if (end < 0 || lines[i].slice(end + 2) !== raw) return null;
        for (const id of lines[i].slice(prefix.length, end).split(' ')) seen.add(id);
        i++;
      }
      i++;
    }
    // Markers are only a hint. Reject even a one-character unrelated edit.
    if (i !== lines.length || compose(spec, seen, true).text !== text) return null;
    return spec.ids.filter(id => seen.has(id));
  }

  function detect(plan, file, text) {
    return identify(prepare(plan, file), text);
  }

  function locate(plan, point, text) {
    const spec = prepare(plan, point.file);
    const state = identify(spec, text);
    const lines = text.split('\n');
    if (state !== null) {
      const clean = state === 'clean';
      const projected = compose(spec, new Set(clean ? spec.ids : state), !clean, point);
      const pos = projected.position;
      if (pos && projected.text === text) {
        const from = lines.slice(0, pos.index).reduce((n, s) => n + s.length + 1, pos.column);
        return { from, to: from + pos.length, line: pos.index + 1 };
      }
    }
    // Read-only lookup for a todo or a divergent document. Never infer
    // permission to write from a successful lookup.
    const needles = [...new Set([point.before, point.after].filter(Boolean))];
    let match = null, offset = 0;
    for (let i = 0; i < lines.length; i++) {
      const active = body(lines[i]);
      for (const needle of needles) {
        const at = active.indexOf(needle);
        if (at < 0) continue;
        if (match || active.lastIndexOf(needle) !== at) fail('正文中有多处匹配，无法唯一定位');
        const from = offset + at;
        match = { from, to: from + needle.length, line: i + 1 };
      }
      offset += lines[i].length + 1;
    }
    return match || fail('未找到对应的正文位置');
  }

  globalThis.AuditPatch = Object.freeze({ render, detect, locate });
  if (typeof module !== 'undefined' && module.exports) module.exports = globalThis.AuditPatch;
})();
