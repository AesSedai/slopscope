// Pure logic of the SlopScope Explorer: lists, filters, search highlighting, decisions and review.json.
// Zero DOM dependencies so unit checks can run directly in Node or a browser.
(function (root, make) {
  if (typeof module === 'object' && module.exports) module.exports = make();
  else root.Core = make();
})(this, function () {
  'use strict';

  // Plain names (docs/design/language.md, Glossary).
  const SORTS = [
    { id: 'lens', label: 'List order' },
    { id: 'act10', label: '10th-best strength' },
    { id: 'plateau_ratio', label: 'Consistency' },
    { id: 'chain_len', label: 'Number of layers' },
    { id: 'enrich_target_vs_ref', label: 'More common than in reference' },
  ];
  const PROBE_SORTS = [
    { id: 'lens', label: 'Audit order' },
    { id: 'redpen-high', label: 'Agrees most with RedPen' },
    { id: 'redpen-low', label: 'Agrees least with RedPen' },
  ];
  const DECISIONS = ['undecided', 'kept', 'dropped', 'all'];
  const VIEWS = ['detail', 'survey'];

  function sortProbe(rows, sort, correlation) {
    if (sort === 'lens') return;
    const direction = sort === 'redpen-high' ? -1 : 1;
    rows.sort((a, b) => {
      const x = correlation(a), y = correlation(b);
      if (x == null || y == null) return Number(x == null) - Number(y == null);
      return direction * (x - y);
    });
  }

  const NO_FILTERS = Object.freeze({
    groups: 0, entropy: 0, dlg: [0, 100], pos: [0, 1], enrich: 0, act10: 0, plateau: 0, chain: 0, boundary: false,
  });
  const within = (v, [lo, hi]) => v >= lo && v <= hi;

  function passes(table, i, f) {
    const c = table.cols;
    if (c.n_groups[i] < f.groups || c.group_entropy[i] < f.entropy || c.enrich_target_vs_ref[i] < f.enrich) return false;
    if (c.act10[i] < f.act10 || c.plateau_ratio[i] < f.plateau || c.chain_len[i] < f.chain) return false;
    if (!within(100 * c.dlg_share[i], f.dlg) || !within(c.rel_pos_mean[i], f.pos)) return false;
    const fam = table.family[i];
    return f.boundary || fam < 0 || !table.families.boundary[fam];
  }

  function select(table, { lens = 'all', sort = 'lens', filters = NO_FILTERS, layer = null, masks = null } = {}) {
    const rows = table.lens_rows[lens].filter(i =>
      (layer === null || table.layer[i] === layer) && (!masks || masks.has(i)) && passes(table, i, filters));
    if (sort !== 'lens') {
      const values = table.cols[sort];
      rows.sort((a, b) => values[b] - values[a]);
    }
    return rows;
  }

  function groupFamilies(table, rows) {
    const seen = new Set();
    const out = [];
    let loose = 0;
    for (const r of rows) {
      const f = table.family[r];
      if (f < 0) loose++;
      else if (!seen.has(f)) {
        seen.add(f);
        out.push(r);
      }
    }
    return { rows: out, loose };
  }

  function indexTable(table) {
    table.rowOf = new Map();
    table.allRank = new Map(table.lens_rows.all.map((row, rank) => [row, rank]));
    table.members = table.families.id.map(() => []);
    for (let i = 0; i < table.n; i++) {
      table.rowOf.set(`${table.layer[i]}.${table.cols.latent_id[i]}`, i);
      if (table.family[i] >= 0) table.members[table.family[i]].push(i);
    }
    return table;
  }

  const straight = s => s.replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\u00a0/g, ' ');

  function matcher(q, regex) {
    if (!q.trim()) return null;
    const src = regex ? straight(q) : straight(q).trim().replace(/\s+/g, ' ').replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
    try { return new RegExp(src, 'gi'); } catch (_) { return null; }
  }

  function segments(text, re) {
    if (!re) return [[text, false]];
    const out = [];
    const s = straight(text);
    let at = 0;
    let m;
    re.lastIndex = 0;
    while ((m = re.exec(s))) {
      if (!m[0]) { re.lastIndex++; continue; }
      if (m.index > at) out.push([text.slice(at, m.index), false]);
      at = m.index + m[0].length;
      out.push([text.slice(m.index, at), true]);
    }
    if (at < text.length) out.push([text.slice(at), false]);
    return out;
  }

  // ---------- sentences: feature emphasis and search marks ----------
  // Highlight offsets are Unicode code points into the original text (docs/review-evidence.md); JavaScript strings
  // index UTF-16 units. unitsAt maps code point offsets to unit offsets so a character outside the BMP counts once.
  function unitsAt(text, points) {
    const out = points.map(() => text.length);
    let cp = 0, unit = 0;
    const order = points.map((p, i) => [p, i]).sort((a, b) => a[0] - b[0]);
    let k = 0;
    for (const ch of text) {
      while (k < order.length && order[k][0] <= cp) out[order[k++][1]] = unit;
      cp++; unit += ch.length;
    }
    return out;
  }

  // Split text into runs [part, { mark, emph }]: `emph` is one feature's highlight ({char_start, char_end}) or null,
  // `re` a search matcher or null. The two never merge: a run can be emphasised, marked, both or neither.
  function paint(text, emph, re) {
    const cuts = new Set([0, text.length]);
    let span = null;
    if (emph && Number.isInteger(emph.char_start) && Number.isInteger(emph.char_end) && emph.char_end > emph.char_start) {
      const [a, b] = unitsAt(text, [emph.char_start, emph.char_end]);
      if (b > a) { span = [a, b]; cuts.add(a); cuts.add(b); }
    }
    const marks = [];
    let at = 0;
    for (const [part, hit] of segments(text, re)) {
      if (hit) { marks.push([at, at + part.length]); cuts.add(at); cuts.add(at + part.length); }
      at += part.length;
    }
    const edges = [...cuts].sort((a, b) => a - b);
    const out = [];
    for (let i = 0; i + 1 < edges.length; i++) {
      const [a, b] = [edges[i], edges[i + 1]];
      const mark = marks.some(([x, y]) => a >= x && b <= y);
      const em = !!span && a >= span[0] && b <= span[1];
      const prev = out[out.length - 1];
      if (prev && prev[1].mark === mark && prev[1].emph === em) prev[0] += text.slice(a, b);
      else out.push([text.slice(a, b), { mark, emph: em }]);
    }
    return out.length ? out : [[text, { mark: false, emph: false }]];
  }

  // ---------- evidence (docs/review-evidence.md) ----------
  const spanOf = (ev, row, key) => ev.sentences[row]?.hits?.[key]?.highlight || null;

  // ---------- strong matches grouped by the words their highlights land on ----------
  // English inflections are a closed set, so folding them is complete: "drops", "dropping" and "dropped" all become
  // "drop". A final silent e is dropped too, because -es, -ed and -ing swallow it: "candle", "candles", "smiled" and
  // "smiling" must meet. No word list is involved; a pronoun or an article can lead a group, and its sentences show why.
  const INFLECTIONS = ["'s", 'ing', 'ed', 'es', 's'];
  function foldWord(word) {
    let w = word.toLowerCase().replace(/\u2019/g, "'");
    for (const suffix of INFLECTIONS) {
      if (w.endsWith(suffix) && w.length - suffix.length >= 3) {
        w = w.slice(0, -suffix.length);
        if (w.length > 3 && w[w.length - 1] === w[w.length - 2] && !'aeiouls'.includes(w[w.length - 1])) w = w.slice(0, -1);
        break;
      }
    }
    if (w.length > 3 && w.endsWith('e')) w = w.slice(0, -1);
    return w;
  }
  // The same words as the Python highlighter (attribution.WORD): letters and digits, joined by ' or -.
  const WORDS = /[\p{L}\p{M}\p{N}]+(?:['\u2019-][\p{L}\p{M}\p{N}]+)*/gu;
  function highlightWords(ev, row, key) {
    const s = ev.sentences[row], span = spanOf(ev, row, key);
    if (!s || !span) return null;
    return Array.from(s.text).slice(span.char_start, span.char_end).join('').match(WORDS) || [];
  }
  // Greedy: the folded word found in the most ungrouped highlights makes a group, until no word is shared by two.
  // Every row lands in exactly one place: a group, `rest` (its highlight shares no word) or `none` (no highlight).
  // Rows keep their given order inside each group (strongest first for evidence rows).
  function wordGroups(ev, key, rows) {
    const words = new Map(), none = [];
    for (const r of rows) {
      const ws = highlightWords(ev, r, key);
      if (ws === null) none.push(r); else words.set(r, ws);
    }
    const folded = new Map([...words].map(([r, ws]) => [r, new Set(ws.map(foldWord))]));
    let left = rows.filter(r => words.has(r));
    const groups = [];
    while (left.length) {
      const count = new Map();
      for (const r of left) for (const f of folded.get(r)) count.set(f, (count.get(f) || 0) + 1);
      let best = null, n = 0;
      for (const [f, c] of count) if (c > n) { best = f; n = c; }
      if (n < 2) break;
      const members = left.filter(r => folded.get(r).has(best));
      const forms = new Map();
      for (const r of members) for (const w of words.get(r)) {
        if (foldWord(w) === best) forms.set(w.toLowerCase(), (forms.get(w.toLowerCase()) || 0) + 1);
      }
      groups.push({ word: best, forms: [...forms].sort((a, b) => b[1] - a[1]).map(([w]) => w), rows: members });
      left = left.filter(r => !folded.get(r).has(best));
    }
    return { groups, rest: left, none };
  }

  // Unseen sentences that cover a feature's strong matches in proportion. Seats go to its highlighted-word groups by
  // largest share (D'Hondt), strongest first inside each, a new source group where possible. `odd` holds up to two
  // matches least like the rest: highlights that share no word, matches with no highlight, then the audit's
  // counterexamples. Nothing is invented: a feature with few matches shows few.
  function sample(ev, key, n = 4, nOdd = 2) {
    const f = ev.by_latent[key];
    const rows = (f?.rows || []).filter(r => ev.sentences[r]?.hits?.[key]);
    const g = wordGroups(ev, key, rows);
    const pools = g.groups.map(x => x.rows), taken = pools.map(() => 0), shown = [], used = new Set();
    while (shown.length < n) {
      let best = -1, q = -1;
      pools.forEach((p, i) => { const v = p.length / (taken[i] + 1); if (taken[i] < p.length && v > q) { q = v; best = i; } });
      if (best < 0) break;
      const fresh = pools[best].filter(r => !shown.includes(r));
      const pick = fresh.find(r => !used.has(ev.sentences[r].group)) ?? fresh[0];
      shown.push(pick); used.add(ev.sentences[pick].group); taken[best]++;
    }
    const counter = (f?.counterexamples || []).filter(r => ev.sentences[r]?.hits?.[key]);
    const odd = [...new Set([...g.rest, ...g.none, ...counter])].filter(r => !shown.includes(r)).slice(0, nOdd);
    // With no shared words at all, fill from the strongest so the column is never empty while matches exist.
    for (const r of rows) { if (shown.length >= n) break; if (!shown.includes(r) && !odd.includes(r)) shown.push(r); }
    return { shown, odd, total: rows.length, rows };
  }

  // ---------- decisions ----------
  // marks: { "layer.latent_id": { layer, latent_id, decision: 'kept'|'dropped'|'', label, note, family_id, metrics, updated_at } }
  const markKey = m => `${m.layer}.${m.latent_id}`;
  const decisionOf = (marks, key) => marks[key]?.decision || 'undecided';
  const marked = (marks, decision) => Object.values(marks).filter(m => m.decision === decision);

  function putMark(marks, table, row, patch, { now }) {
    const fam = table.family[row];
    const layer = table.layer[row], latent_id = table.cols.latent_id[row];
    const key = markKey({ layer, latent_id });
    const metrics = {};
    for (const [k, v] of Object.entries(table.cols)) {
      if (k !== 'latent_id') metrics[k] = v[row];
    }
    const mark = {
      decision: '', label: '', note: '', ...marks[key], ...patch,
      layer, latent_id, family_id: fam < 0 ? null : table.families.id[fam],
      metrics, updated_at: now,
    };
    return { ...marks, [key]: mark };
  }

  function counts(rows, keyOf, marks) {
    const out = { undecided: 0, kept: 0, dropped: 0, all: rows.length };
    for (const r of rows) out[decisionOf(marks, keyOf(r))]++;
    return out;
  }

  // ---------- review.json ----------
  const SCHEMA = 'slopscope-review/1';
  const FIELDS = new Set(['layer', 'latent_id', 'family_id', 'metrics', 'label', 'note', 'updated_at']);

  function exportReview(marks) {
    const out = d => marked(marks, d).sort((a, b) => a.layer - b.layer || a.latent_id - b.latent_id)
      .map(({ layer, latent_id, family_id, label, note, metrics, updated_at }) =>
        ({ layer, latent_id, family_id, label, note, metrics, updated_at }));
    return { schema: SCHEMA, latents: out('kept'), dropped: out('dropped') };
  }

  // Strict on purpose: Explorer shows as kept exactly what `build` will accept (audit/calibration.py).
  function importReview(marks, file) {
    if (!file || typeof file !== 'object' || !Array.isArray(file.latents)
        || Object.keys(file).some(k => !['schema', 'latents', 'dropped'].includes(k))
        || ('schema' in file && file.schema !== SCHEMA)
        || ('dropped' in file && !Array.isArray(file.dropped))) throw new Error('Not a slopscope-review/1 file');
    const out = { ...marks };
    const whole = v => Number.isInteger(v) && v >= 0;
    for (const [list, decision] of [[file.latents, 'kept'], [file.dropped || [], 'dropped']]) {
      for (const m of list) {
        if (!m || !whole(m.layer) || !whole(m.latent_id)) throw new Error('Invalid latent ID');
        if (Object.keys(m).some(k => !FIELDS.has(k))) throw new Error('Unknown field in a review entry');
        out[markKey(m)] = {
          layer: m.layer, latent_id: m.latent_id, decision,
          label: m.label || '', note: m.note || '', family_id: m.family_id ?? null,
          metrics: m.metrics ?? {}, updated_at: m.updated_at || '',
        };
      }
    }
    return out;
  }

  // ---------- page state in the URL ----------
  const START = Object.freeze({
    tab: 'overview', view: 'detail', lens: 'all', layer: null, decision: 'undecided',
    sort: 'lens', q: '', re: false, cur: '', filters: NO_FILTERS,
  });
  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);

  function toHash(s) {
    if (s.tab === 'overview') return '#overview';
    const p = new URLSearchParams();
    p.set('view', s.view);
    p.set('list', s.lens);
    if (s.layer !== null) p.set('layer', s.layer);
    if (s.decision !== 'undecided') p.set('show', s.decision);
    if (s.sort !== 'lens') p.set('sort', s.sort);
    if (s.q) p.set('q', s.q);
    if (s.re) p.set('re', '1');
    if (s.cur) p.set('f', s.cur);
    for (const [k, v] of Object.entries(s.filters)) {
      if (!same(v, NO_FILTERS[k])) p.set(k, Array.isArray(v) ? v.join('-') : Number(v));
    }
    return `#features?${p}`;
  }

  function fromHash(hash, layers, lenses, defaultLens = 'all') {
    const [tab, query] = hash.replace(/^#/, '').split('?');
    if (tab !== 'features' && tab !== 'browse') return { ...START, lens: defaultLens };

    const p = new URLSearchParams(query || '');
    const pick = (k, allowed, fallback) => (allowed.includes(p.get(k)) ? p.get(k) : fallback);
    const filters = { ...NO_FILTERS };
    for (const [k, base] of Object.entries(NO_FILTERS)) {
      if (!p.has(k)) continue;
      const v = p.get(k).split('-').map(Number);
      if (v.some(Number.isNaN)) continue;
      if (Array.isArray(base)) {
        if (v.length === 2 && v[0] <= v[1]) filters[k] = v;
      } else {
        filters[k] = typeof base === 'boolean' ? v[0] === 1 : v[0];
      }
    }
    const layer = p.has('layer') ? Number(p.get('layer')) : null;
    const lens = pick('list', [...lenses.map(l => l.id), 'audit'], p.get('lens') === 'audit' ? 'audit' : defaultLens);
    const cur = p.get('f') || p.get('pin') || '';
    return {
      tab: 'features',
      view: pick('view', VIEWS, START.view),
      lens,
      layer: layers.includes(layer) ? layer : null,
      decision: pick('show', DECISIONS, START.decision),
      sort: pick('sort', (lens === 'audit' ? PROBE_SORTS : SORTS).map(x => x.id), START.sort),
      q: p.get('q') || '',
      re: p.get('re') === '1',
      cur: /^\d+\.\d+$/.test(cur) ? cur : '',
      filters,
    };
  }

  function ticks(lo, hi, count = 4) {
    const raw = (hi - lo) / count || 1;
    const mag = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => s >= raw * 0.999);
    const out = [];
    for (let k = Math.floor(lo / step); ; k++) {
      out.push(+(k * step).toPrecision(12));
      if (k * step >= hi - step * 1e-9) return out;
    }
  }

  return {
    SORTS, PROBE_SORTS, DECISIONS, VIEWS, sortProbe, NO_FILTERS, select, groupFamilies, indexTable,
    matcher, segments, paint, foldWord, wordGroups, sample, markKey, decisionOf, marked, putMark, counts,
    exportReview, importReview, START, toHash, fromHash, ticks, same,
  };
});
