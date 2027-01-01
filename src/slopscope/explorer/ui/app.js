'use strict';
/* global Core */
// SlopScope Explorer. Layout and words follow docs/design/language.md; parts are drawn in docs/design/library.html.
const $ = id => document.getElementById(id);
const PAGE = 60;

function h(tag, props = {}, ...children) {
  const svg = ['svg', 'g', 'path', 'rect', 'line', 'circle', 'text'].includes(tag);
  const e = svg ? document.createElementNS('http://www.w3.org/2000/svg', tag) : document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k.startsWith('--')) e.style.setProperty(k, v);
    else if (k === 'style') Object.assign(e.style, v);
    else if (k === 'value') e.value = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...children.flat(Infinity).filter(c => c !== null && c !== undefined && c !== false));
  return e;
}
const int = v => Number(v).toLocaleString('en-US');
const two = v => Number(v).toFixed(2);
const plural = (n, one, many = `${one}s`) => `${int(n)} ${n === 1 ? one : many}`;
const kbd = k => h('span', { class: 'kbd', 'aria-hidden': 'true' }, k);
const editing = () => document.activeElement?.matches?.('input,textarea,select');

let overview, state = { ...Core.START }, t = null;
let auditByLatent = {}, auditRows = [], probeCount = 0, redpen = null;
const defaultLens = () => (overview.has_audit ? 'audit' : 'strong');
const lensById = id => overview.lenses.find(l => l.id === id);
const rowKey = r => `${t.layer[r]}.${t.cols.latent_id[r]}`;
const auditFor = r => auditByLatent[rowKey(r)];
const featureName = r => `Feature ${t.cols.latent_id[r]} · layer ${t.layer[r]}`;

// ---------- problems: one line, one cause at a time ----------
const problems = new Map();
const ORDER = ['readonly', 'unreadable', 'server', 'write', 'data', 'search'];
function problem(cause, message) {
  if (message) problems.set(cause, message); else problems.delete(cause);
  const first = ORDER.find(c => problems.has(c));
  $('problem').textContent = first ? problems.get(first) : '';
  $('problem').hidden = !first;
  drawSave();
}

// ---------- data ----------
async function getJSON(url, options) {
  let r;
  try { r = await fetch(url, options); } catch (e) {
    if (e.name !== 'AbortError') problem('server', serverLine());
    throw e;
  }
  problems.delete('server');
  const body = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok || body.error) throw Object.assign(new Error(body.error), body);
  return body;
}
let tablePromise;
function loadTable() {
  tablePromise ??= getJSON(`data/browse_mean.json?v=${overview.build_id}`).then(x => {
    t = Core.indexTable(x);
    t.full = new Map();
    t.layers = {};
    auditRows = Object.keys(auditByLatent).map(k => t.rowOf.get(k)).filter(r => r !== undefined);
    return t;
  }).catch(e => { tablePromise = null; throw e; });
  return tablePromise;
}
// Evidence (unseen sentences, highlights, related features) is about 9 MB, so it loads only when a checked-feature
// view needs it, once per build. ev stays null for older runs, and evidenceLost says it was there but didn't load.
let evidencePromise = null, ev = null, evidenceLost = false, batchList = [], batchOf = new Map();
function loadEvidence() {
  if (!overview.has_evidence || ev) return Promise.resolve(ev);
  evidencePromise ??= getJSON(`data/evidence.json?v=${overview.build_id}`).then(x => {
    ev = x; evidenceLost = false;
    batchList = ev.groups;
    batchOf = new Map(batchList.flatMap(b => b.map(k => [k, b])));
    samples.clear();
    return ev;
  }).catch(e => { evidencePromise = null; evidenceLost = true; throw e; });
  return evidencePromise;
}
const evFor = key => ev?.by_latent?.[key] || null;
const batchFor = key => (state.lens === 'audit' && batchOf.get(key)) || [key];
const samples = new Map();
const sampleFor = key => { if (!samples.has(key)) samples.set(key, Core.sample(ev, key)); return samples.get(key); };

let wanted = null;
function fetchExamples(row) {
  if (t.full.has(row)) return Promise.resolve(t.full.get(row));
  const keep = ({ rows, examples }) => rows.forEach((r, i) => t.full.set(r, examples[i]));
  if (state.layer !== null && t.layer[row] === state.layer && state.lens !== 'audit') {
    const L = state.layer;
    t.layers[L] ??= getJSON(`api/layer?layer=${L}`).then(keep).catch(e => { delete t.layers[L]; throw e; });
    return t.layers[L].then(() => t.full.get(row));
  }
  if (!wanted) {
    const batch = wanted = { rows: new Set() };
    batch.done = Promise.resolve().then(() => {
      wanted = null;
      return getJSON(`api/latents?rows=${[...batch.rows].join(',')}`).then(keep);
    });
  }
  wanted.rows.add(row);
  return wanted.done.then(() => t.full.get(row));
}

// ---------- decisions and saving (P3: saved when made) ----------
let marks = {}, saved = { readonly: false, path: '', run: '' }, undoStack = [];
let dirty = false, inflight = false, unsaved = 0, retryTimer = null, delay = 1000, everSaved = false;
const PENDING = 'slopscope-pending';
const serverLine = () => `Can't reach the SlopScope server. You can keep reviewing; ${unsaved ? plural(unsaved, 'decision') + ' will be' : 'decisions are'} saved when it answers.`;

function drawSave() {
  const el = $('save');
  const hidden = ['readonly', 'server', 'write'].some(c => problems.has(c));
  el.hidden = hidden || !overview;
  if (hidden) return;
  if (inflight && el.dataset.slow) el.replaceChildren(h('span', { class: 'dots pulse' }, h('i'), h('i'), h('i')), 'Saving');
  else if (everSaved) el.replaceChildren(h('span', { class: 'ok' }), 'Saved to review.json');
  else el.replaceChildren('Decisions save to review.json');
}
function stash() {
  try { localStorage.setItem(PENDING, JSON.stringify({ path: saved.path, review: Core.exportReview(marks) })); } catch (_) { /* best effort */ }
}
function changed() { dirty = true; unsaved++; stash(); flush(); }
async function flush() {
  if (saved.readonly || inflight || !dirty) return;
  clearTimeout(retryTimer); retryTimer = null;
  inflight = true; dirty = false;
  const n = unsaved, slow = setTimeout(() => { $('save').dataset.slow = '1'; drawSave(); }, 500);
  try {
    const r = await fetch('api/review', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(Core.exportReview(marks)) });
    const body = await r.json().catch(() => ({}));
    if (r.status === 409) { saved.readonly = true; problem('readonly', readonlyLine()); return; }
    if (!r.ok) {
      dirty = true;
      problem('write', body.detail ? `Not saved: ${body.detail}` : 'Not saved: the server refused to write review.json.');
      if (r.status >= 500) retryTimer = setTimeout(flush, delay = Math.min(delay * 2, 30000));
      return;
    }
    unsaved = Math.max(0, unsaved - n); everSaved = true; delay = 1000;
    problems.delete('server'); problems.delete('write');
    if (body.set_aside) problem('unreadable', null);
    if (!dirty) try { localStorage.removeItem(PENDING); } catch (_) { /* best effort */ }
    problem('server', null);
  } catch (_) {
    dirty = true;
    problem('server', serverLine());
    retryTimer = setTimeout(flush, delay);
    delay = Math.min(delay * 2, 30000);
  } finally {
    clearTimeout(slow); delete $('save').dataset.slow;
    inflight = false; drawSave();
    if (dirty && !retryTimer && !saved.readonly && !problems.has('write')) flush();
  }
}
const unreadableLine = why => `review.json couldn't be read: ${why.replace(/\.$/, '')}. Your next decision starts a new file and keeps the old one beside it.`;
const readonlyLine = () => 'Decisions are not being saved: this Explorer was started without a review file. Start it with slopscope review <run folder>.';

async function loadReview() {
  let got;
  try { got = await getJSON('api/review', { cache: 'no-store' }); } catch (_) { return; }
  saved = { readonly: !!got.readonly, path: got.path || '', run: got.run || '' };
  if (saved.readonly) problem('readonly', readonlyLine());
  if (got.problem) problem('unreadable', unreadableLine(got.problem));
  else if (got.review) {
    try { marks = Core.importReview({}, got.review); everSaved = true; } catch (e) {
      problem('unreadable', unreadableLine(e.message));
    }
  }
  try {
    const pending = JSON.parse(localStorage.getItem(PENDING) || 'null');
    if (pending && pending.path === saved.path && !saved.readonly) { marks = Core.importReview({}, pending.review); changed(); }
  } catch (_) { /* a stale or foreign stash is ignored */ }
}

let marksVersion = 0;
function setMark(row, patch) {
  marksVersion++;
  marks = Core.putMark(marks, t, row, patch, { now: new Date().toISOString() });
  changed();
}

// ---------- routing ----------
const hrefFor = patch => Core.toHash({ ...state, ...patch });
function go(patch, { replace = false } = {}) {
  const hash = hrefFor(patch);
  if (hash === location.hash) return;
  if (replace) { history.replaceState(null, '', hash); route(); } else location.hash = hash;
}
function route() {
  state = Core.fromHash(location.hash, overview.layers, overview.lenses, defaultLens());
  for (const a of document.querySelectorAll('[data-tab]')) {
    if (a.dataset.tab === state.tab) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  }
  $('overview').hidden = state.tab !== 'overview';
  $('features').hidden = state.tab !== 'features';
  document.body.classList.toggle('on-features', state.tab === 'features');
  hideTip();
  if (state.tab === 'features') renderFeatures(); else renderOverview();
}

// ---------- the list ----------
let found = { key: '', masks: null }, searching = null, turn = 0, view = null;

async function search() {
  if (!state.q) return null;
  const key = JSON.stringify([state.q, state.re]);
  if (found.key === key) return found.masks;
  searching?.abort();
  searching = new AbortController();
  const r = await getJSON(`api/search?${new URLSearchParams({ q: state.q, re: state.re ? 1 : 0 })}`, { signal: searching.signal });
  found = { key, masks: new Map(r.rows.map((row, i) => [row, r.masks[i]])) };
  return found.masks;
}
const SEARCH_PROBLEM = {
  pattern: e => `That regular expression doesn't work: ${e.detail}.`,
  timeout: e => `The search stopped after ${e.detail} s. Try a narrower pattern.`,
};

// The member of a row's family that the page shows: the one in the URL, else a decided one, else the row itself.
function shown(row) {
  const fam = t.family[row];
  if (fam < 0 || state.layer !== null || state.lens === 'audit') return row;
  const members = t.members[fam];
  const cur = state.cur ? t.rowOf.get(state.cur) : undefined;
  if (cur !== undefined && members.includes(cur)) return cur;
  return members.find(m => Core.decisionOf(marks, rowKey(m)) !== 'undecided') ?? row;
}
const decisionAt = row => Core.decisionOf(marks, rowKey(shown(row)));

function buildList(masks) {
  const families = state.layer === null && state.lens !== 'audit';
  let rows;
  if (state.lens === 'audit') {
    rows = (ev ? batchList.flat().map(k => t.rowOf.get(k)).filter(r => r !== undefined) : auditRows).filter(r => !masks || masks.has(r));
    if (redpen) Core.sortProbe(rows, state.sort, r => auditFor(r).redpen?.pearson_r);
  } else {
    rows = Core.select(t, { lens: state.lens, sort: state.sort, filters: state.filters, layer: state.layer, masks });
    if (families) rows = Core.groupFamilies(t, rows).rows;
  }
  const counts = { undecided: 0, kept: 0, dropped: 0, all: rows.length };
  for (const r of rows) counts[decisionAt(r)]++;
  const visible = state.decision === 'all' ? rows : rows.filter(r => decisionAt(r) === state.decision);
  return { all: rows, rows: visible, counts, masks };
}
function currentIndex(list) {
  if (!state.cur || !t.rowOf.has(state.cur)) return list.rows.length ? 0 : -1;
  const cur = t.rowOf.get(state.cur), fam = t.family[cur];
  const byFamily = state.layer === null && state.lens !== 'audit' && fam >= 0;
  const i = list.rows.findIndex(r => r === cur || (byFamily && t.family[r] === fam));
  return i;
}

async function renderFeatures() {
  const mine = ++turn;
  syncToolbar();
  let masks;
  if (overview.has_evidence && !ev) {
    const app = $('app');
    if (!app.children.length) app.replaceChildren(h('p', { class: 'boot' }, 'Loading unseen sentences…'));
    try { await loadEvidence(); } catch (_) { /* Detail falls back to the audit's own sample and says so */ }
    if (mine !== turn) return;
  }
  try {
    await loadTable();
    masks = await search();
    problem('search', null);
  } catch (e) {
    if (mine !== turn) return;
    if (SEARCH_PROBLEM[e.message]) { problem('search', SEARCH_PROBLEM[e.message](e)); masks = new Map(); } else {
      if (!problems.has('server')) problem('data', "The run's data couldn't be loaded. Restart slopscope review and reload this page.");
      return;
    }
  }
  if (mine !== turn) return;
  const list = buildList(masks);
  let i = currentIndex(list);
  if (i < 0 && list.rows.length) {
    // the current feature left this list (decided, or filtered out): stay at the same place in the list
    i = Math.min(view?.index ?? 0, list.rows.length - 1);
  }
  const cur = i >= 0 ? shown(list.rows[i]) : null;
  if (cur !== null && rowKey(cur) !== state.cur) history.replaceState(null, '', hrefFor({ cur: rowKey(cur) }));
  if (cur !== null) state.cur = rowKey(cur);
  const sig = JSON.stringify([state.view, state.lens, state.layer, state.decision, state.sort, state.q, state.re, state.filters, marksVersion, list.rows.length]);
  const app = $('app');
  if (view && view.sig === sig && view.swap && list.rows.length) {
    // Only the current feature changed: move the marker and swap the feature, so the list doesn't move.
    view.list = list; view.index = i; view.cur = cur;
    view.swap(i, cur);
    return;
  }
  const keepScroll = view && view.kind === state.view ? view.scroll() : null;
  view = { kind: state.view, sig, list, index: i, cur, scroll: () => null, swap: null };
  syncCounts(list);
  if (!list.rows.length) { app.className = 'app'; app.replaceChildren(nothing(list)); return; }
  if (state.view === 'survey') renderSurvey(app, list, i, cur, keepScroll); else renderDetail(app, list, i, cur, keepScroll);
}
function markCurrent(container, list, i) {
  for (const e of container.querySelectorAll('[aria-current=true]')) e.removeAttribute('aria-current');
  const el = container.querySelector(`[data-row="${list.rows[i]}"]`);
  if (el) { el.setAttribute('aria-current', 'true'); el.scrollIntoView({ block: 'nearest' }); }
}
// Fill an element from a feature's examples: at once when they are loaded, else when they arrive.
function withExamples(row, fill) {
  if (t.full.has(row)) fill(t.full.get(row));
  else fetchExamples(row).then(ex => fill(ex || [])).catch(() => {});
}

function nothing(list) {
  const lens = state.lens === 'audit' ? 'Checked features' : lensById(state.lens)?.label;
  if (!list.all.length) {
    if (state.q) return h('div', { class: 'nothing' }, h('p', {}, `No features in ${lens} have training examples or groups matching “${state.q}”.`), h('button', { class: 'btn', type: 'button', onclick: () => go({ q: '' }, { replace: true }) }, 'Clear the search'));
    if (!Core.same(state.filters, Core.NO_FILTERS)) return h('div', { class: 'nothing' }, h('p', {}, 'No features pass these filters.'), h('button', { class: 'btn', type: 'button', onclick: () => go({ filters: Core.NO_FILTERS }, { replace: true }) }, 'Reset filters'));
    return h('div', { class: 'nothing' }, h('p', {}, `${lens} is empty for this run.`));
  }
  if (state.decision === 'undecided') {
    const run = saved.run || '<run folder>';
    return h('div', { class: 'done' }, h('h2', {}, `All ${int(list.all.length)} decided`),
      h('p', {}, 'To build the scoring bank from the kept features, run ', h('code', {}, `slopscope build ${run}`), '.'));
  }
  return h('div', { class: 'nothing' }, h('p', {}, `No ${state.decision} features in ${lens} yet.`));
}

// ---------- toolbar ----------
function syncToolbar() {
  const lists = [...(overview.has_audit ? [['audit', `Checked features · ${int(Object.keys(auditByLatent).length)}`]] : []),
    ...overview.lenses.map(l => [l.id, l.label])];
  const sel = $('list');
  if (!sel.options.length) sel.append(...lists.map(([id, label]) => h('option', { value: id }, label)));
  sel.value = state.lens;
  sel.title = state.lens === 'audit' ? 'Features the audit tested on unseen sentences' : lensById(state.lens)?.about || '';
  for (const b of $('views').querySelectorAll('button')) b.setAttribute('aria-pressed', b.dataset.value === state.view);
  if (!editing()) $('q').value = state.q;
  $('re').setAttribute('aria-pressed', state.re);
  const active = activeFilters();
  $('filters-btn').textContent = active ? `Filters · ${active}` : 'Filters';
  if (!$('filters').hidden) drawFilters();
}
function syncCounts(list) {
  const c = list.counts, labels = { undecided: 'Undecided', kept: 'Kept', dropped: 'Dropped', all: 'All' };
  $('decision').replaceChildren(...Core.DECISIONS.map(d => h('button', { type: 'button', 'aria-pressed': d === state.decision ? 'true' : 'false',
    onclick: () => go({ decision: d }, { replace: true }) }, labels[d], d === 'all' ? null : h('span', { class: 'n' }, int(c[d])))));
  const n = Math.max(1, c.all), decided = c.kept + c.dropped;
  const [k, d] = $('edge').children;
  k.style.width = `${100 * c.kept / n}%`; d.style.width = `${100 * c.dropped / n}%`;
  $('edge').setAttribute('aria-label', `${int(decided)} of ${int(c.all)} decided`);
  $('edge').title = `${int(decided)} of ${int(c.all)} decided`;
}
function activeFilters() {
  return Object.keys(Core.NO_FILTERS).filter(k => !Core.same(state.filters[k], Core.NO_FILTERS[k])).length
    + (state.layer !== null) + (state.sort !== 'lens');
}

function drawFilters() {
  const panel = $('filters'), audit = state.lens === 'audit';
  const set = (key, value) => go({ filters: { ...state.filters, [key]: value } }, { replace: true });
  const field = (label, out, control, entry) => h('div', { class: 'field' },
    h('div', { class: 'field-head' }, h('label', {}, entry ? term(label, entry) : label), out), control);
  const least = (key, label, max, step, show, entry) => {
    const v = state.filters[key];
    return field(label, h('output', {}, v ? `${show(v)} or more` : 'any'),
      h('div', { class: 'track' }, h('input', { type: 'range', min: 0, max, step, value: v, 'aria-label': label, oninput: e => set(key, +e.target.value) })), entry);
  };
  const range = (key, label, max, step, show, entry) => {
    const [lo, hi] = state.filters[key];
    const a = h('input', { type: 'range', min: 0, max, step, value: lo, 'aria-label': `${label}, lowest` });
    const b = h('input', { type: 'range', min: 0, max, step, value: hi, 'aria-label': `${label}, highest` });
    a.addEventListener('input', () => set(key, [Math.min(+a.value, +b.value), +b.value]));
    b.addEventListener('input', () => set(key, [+a.value, Math.max(+a.value, +b.value)]));
    return field(label, h('output', {}, `${show(lo)} to ${show(hi)}`), h('div', { class: 'track' }, a, b), entry);
  };
  const sorts = audit ? (redpen ? Core.PROBE_SORTS : []) : Core.SORTS;
  const boundaryCount = t ? t.families.boundary.filter(Boolean).length : 0;
  panel.replaceChildren(...[
    h('p', { class: 'about' }, audit ? 'Features the audit tested on unseen sentences, in audit order.' : lensById(state.lens)?.about),
    audit ? null : field('Layer', null, h('select', { class: 'sel', 'aria-label': 'Layer', onchange: e => go({ layer: e.target.value === '' ? null : +e.target.value, cur: '' }, { replace: true }) },
      h('option', { value: '' }, 'All layers'), overview.layers.map(L => h('option', { value: L }, `Layer ${L}`))), 'Layer'),
    sorts.length ? field('Order', null, h('select', { class: 'sel', 'aria-label': 'Order', onchange: e => go({ sort: e.target.value }, { replace: true }) },
      sorts.map(s => h('option', { value: s.id }, s.label)))) : null,
    audit ? null : [
      least('act10', '10th-best strength', 1, 0.01, two, '10th-best strength'),
      least('plateau', 'Consistency', 1, 0.05, two, 'Consistency'),
      least('chain', 'Number of layers', overview.layers.length, 1, String, 'Also in layers'),
      least('groups', 'Groups', 200, 5, int, 'Group'),
      least('entropy', 'Spread across groups', 1, 0.05, two, 'Spread across groups'),
      range('dlg', 'In dialogue', 100, 5, v => `${v}%`, 'In dialogue'),
      range('pos', 'Where in a reply', 1, 0.05, two, 'Where in a reply'),
      least('enrich', 'More common than in reference', 10, 0.5, v => `${v}×`, 'More common than in reference'),
      h('label', { class: 'check' }, h('input', { type: 'checkbox', checked: state.filters.boundary, onchange: e => set('boundary', e.target.checked) }),
        `Show features that fire on chat-format tokens (${int(boundaryCount)})`),
    ],
    h('button', { type: 'button', class: 'btn', disabled: !activeFilters(), onclick: () => go({ filters: Core.NO_FILTERS, layer: null, sort: 'lens' }, { replace: true }) }, 'Reset filters'),
  ].flat().filter(Boolean));
  const selects = panel.querySelectorAll('select');
  if (!audit && selects[0]) selects[0].value = state.layer === null ? '' : String(state.layer);
  const order = [...selects].find(s => s.getAttribute('aria-label') === 'Order');
  if (order) order.value = state.sort;
}

// ---------- parts of a feature ----------
const GLOSSARY = new Map([...document.querySelectorAll('.glossary > div')].map(d => [d.querySelector('dt').textContent.toLowerCase(), d.id]));
function term(text, entry = text) {
  const id = GLOSSARY.get(entry.toLowerCase());
  return id ? h('span', { class: 'term', role: 'button', tabindex: 0, 'data-entry': id, title: 'What this means' }, text) : text;
}
function head(row) {
  return h('div', { class: 'lv-head' }, h('h2', {}, featureName(row)),
    h('span', { class: 'sub' }, `fires on ${int(t.cols.fire_count[row])} sentences in ${int(t.cols.n_groups[row])} `, term('groups', 'Group')));
}
function strip(row) {
  const fam = t.family[row];
  if (fam < 0 || t.members[fam].length < 2) return null;
  const at = new Map();
  for (const r of t.members[fam]) if (!at.has(t.layer[r]) || t.allRank.get(r) < t.allRank.get(at.get(t.layer[r]))) at.set(t.layer[r], r);
  return h('div', { class: 'strip-row' }, h('span', { class: 'strip-label' }, term('Also in layers')),
    h('div', { class: 'strip', role: 'group', 'aria-label': 'Also in layers' }, overview.layers.map(L => {
      const r = at.get(L);
      if (r === undefined) return h('span', { class: 'cell' });
      const on = t.layer[row] === L;
      return h('button', { type: 'button', class: 'cell', 'aria-pressed': on ? 'true' : 'false', 'aria-label': `Layer ${L}`,
        title: `Layer ${L}`, onclick: () => go({ cur: rowKey(on ? row : r) }, { replace: true }) }, String(L));
    })));
}

// Evidence bands. Each band shows `n` rows and expands in place.
// ---------- Detail: a batch of related features ----------
// Detail shows one batch at a time (the audit's evidence.groups; any other feature is a batch of one), each feature as
// a band: training examples on the left ("is there one thing here?"), unseen strong matches on the right ("does it
// hold on new text?"). Highlights exist only for unseen sentences, from `audit --gpus`. Each band has its own Keep and
// Drop; the keys act on the current one.
function painted(text, span, re = Core.matcher(state.q, state.re)) {
  return Core.paint(text, span, re).map(([part, f]) => {
    const inner = f.mark ? h('mark', {}, part) : part;
    return f.emph ? h('em', { class: 'hl' }, inner) : inner;
  });
}
function unseenItem(row, key) {
  const s = ev.sentences[row], span = s.hits[key]?.highlight;
  return h('li', { class: 'sx' }, h('div', { class: 'said' }, ...painted(s.text, span)),
    h('div', { class: 'from' }, h('span', {}, s.group), span || !ev.n_highlights ? null : h('span', {}, term('no highlight', 'Highlight'))));
}
function trainingItem(e) {
  const [, text, group] = e;
  return h('li', { class: 'sx' }, h('div', { class: 'said' }, ...painted(text, null)), h('div', { class: 'from' }, h('span', {}, group)));
}
// A column that shows its first items and opens the rest in place, a page at a time; how far is kept per feature.
const opened = new Map();
function column(id, items, first) {
  const ol = h('ol', { class: 's-list' }), foot = h('div', {});
  const draw = () => {
    const n = opened.get(id) || first, left = items.length - n;
    ol.replaceChildren(...items.slice(0, n).map(make => make()));
    foot.replaceChildren(...(left > 0 ? [h('button', { type: 'button', class: 'btn plain more', onclick: () => { opened.set(id, n + 50); draw(); } },
      `${int(Math.min(50, left))} more`)] : []));
  };
  draw();
  return [ol, foot];
}
function trainingColumn(row, masks) {
  const key = rowKey(row), hits = masks?.get(row) || 0;
  const box = h('div', { class: 'col-t' }, h('ol', { class: 's-list' }, h('li', { class: 'sx', style: { minHeight: '96px' } })));
  withExamples(row, ex => {
    const order = [...ex.keys()].sort((a, b) => (hits >> b & 1) - (hits >> a & 1));
    box.replaceChildren(...column(`t:${key}`, order.map(i => () => trainingItem(ex[i])), 4));
  });
  return box;
}
function unseenColumn(key) {
  const sm = sampleFor(key), box = h('div', { class: 'col-u' });
  const draw = () => {
    if (!sm.total) return box.replaceChildren(h('p', { class: 'note-line' }, `No strong matches among ${plural(probeCount, 'unseen sentence')}.`));
    if (opened.has(`u:${key}`)) {
      return box.replaceChildren(...column(`u:${key}`, sm.rows.map(r => () => unseenItem(r, key)), 50),
        h('button', { type: 'button', class: 'btn plain more', onclick: () => { opened.delete(`u:${key}`); draw(); } }, 'Back to the sample'));
    }
    box.replaceChildren(h('ol', { class: 's-list' }, sm.shown.map(r => unseenItem(r, key))),
      ...(sm.odd.length ? [h('p', { class: 'odd-head' }, 'Least like the rest'), h('ol', { class: 's-list' }, sm.odd.map(r => unseenItem(r, key)))] : []),
      ...(sm.total > sm.shown.length + sm.odd.length ? [h('button', { type: 'button', class: 'btn plain more', onclick: () => { opened.set(`u:${key}`, 50); draw(); } },
        `All ${int(sm.total)}, strongest first`)] : []));
  };
  draw();
  return box;
}
function unseenFor(row) {
  const key = rowKey(row);
  if (evFor(key)) return unseenColumn(key);
  const why = !auditFor(row)
    ? (overview.has_audit ? 'Not checked on unseen sentences. Run slopscope audit on this list to add them.'
      : 'No unseen sentences yet. Run slopscope audit to test features on text held back from training.')
    : evidenceLost ? "The unseen sentences didn't load. Reload the page to try again."
      : "This run's audit has no unseen-sentence evidence. Run slopscope audit again to add it.";
  return h('div', { class: 'col-u' }, h('p', { class: 'note-line' }, why));
}
function bandHead(row) {
  const key = rowKey(row), current = key === state.cur;
  return h('div', { class: 'band-head' }, dot(Core.decisionOf(marks, key)),
    h('h3', {}, featureName(row)), h('span', { class: 'sub' }, evFor(key) ? `${plural(evFor(key).rows.length, 'strong match', 'strong matches')} in unseen text`
      : `fires on ${plural(t.cols.fire_count[row], 'training sentence')}`),
    h('div', { class: 'end' }, words(row, { named: true, onfocus: () => { if (state.cur !== key) go({ cur: key }, { replace: true }); } }),
      decideButtons(row, current)));
}
// Under 1100 px the columns stack and each shows its own heading (the column heads above are hidden).
const headed = (el, label) => { el.dataset.head = label; return el; };
function band(row, masks) {
  const key = rowKey(row), d = Core.decisionOf(marks, key);
  return h('section', { class: `fband${d === 'dropped' ? ' dropped' : ''}`, 'data-key': key, 'aria-current': key === state.cur ? 'true' : null, 'aria-label': featureName(row),
    onclick: e => { if (!e.target.closest('button,input,a,.term') && state.cur !== key) go({ cur: key }, { replace: true }); } },
  bandHead(row), h('div', { class: 'band-cols' }, headed(trainingColumn(row, masks), 'In training text'), headed(unseenFor(row), 'In unseen text')));
}
function batchView(cur, masks) {
  const b = batchFor(rowKey(cur));
  const rows = b.map(k => t.rowOf.get(k)).filter(r => r !== undefined);
  const done = b.filter(k => Core.decisionOf(marks, k) !== 'undecided').length;
  return h('div', { class: 'read' }, h('div', { class: 'batch' },
    h('div', { class: 'batch-head' },
      h('h2', {}, b.length > 1 ? `${b.length} related features` : 'One feature'),
      h('span', { class: 'n' }, b.length > 1 ? [`${done} of ${b.length} decided · `, term('related', 'Related features'), ' because they fire on many of the same unseen sentences']
        : evFor(b[0]) ? 'No other checked feature fires on enough of the same unseen sentences.' : null),
      ev && !ev.n_highlights ? h('span', { class: 'n' }, 'This audit ran without --gpus, so unseen sentences have no highlights.') : null,
      h('div', { class: 'end' }, undoButton())),
    h('div', { class: 'cols-head' },
      h('div', {}, h('b', {}, term('In training text', 'Training examples')), h('span', {}, ' · strongest first · is there one thing here?')),
      h('div', {}, h('b', {}, term('In unseen text', 'Unseen sentences')), h('span', {}, ' · spread across its strong matches · does it hold?'))),
    rows.map(r => band(r, masks))));
}

// Keep and Drop for `row`; the key hints show only where the keys act (the current feature).
function decideButtons(row, keys = true) {
  const d = Core.decisionOf(marks, rowKey(row));
  return h('div', { class: 'decide' },
    h('button', { type: 'button', class: 'btn keep', 'aria-pressed': d === 'kept' ? 'true' : 'false', onclick: () => decide('kept', row) }, d === 'kept' ? 'Kept' : 'Keep', keys ? kbd('A') : null),
    h('button', { type: 'button', class: 'btn drop', 'aria-pressed': d === 'dropped' ? 'true' : 'false', onclick: () => decide('dropped', row) }, d === 'dropped' ? 'Dropped' : 'Drop', keys ? kbd('X') : null));
}
const dot = d => h('span', { class: `dm ${d === 'undecided' ? '' : d}`, 'aria-label': d === 'undecided' ? 'Undecided' : d === 'kept' ? 'Kept' : 'Dropped' });
function undoButton() {
  const last = undoStack[undoStack.length - 1];
  if (!last) return null;
  const was = last.next || 'undecided';
  return h('button', { type: 'button', class: 'btn plain', onclick: undo }, `Undo: ${was === 'undecided' ? 'cleared' : was} feature ${last.key.split('.')[1]}`, kbd('U'));
}
// Label and note for `row`. `named` puts the feature in the field's accessible name, for pages showing several.
function words(row, { named = false, onfocus = null } = {}) {
  const m = marks[rowKey(row)] || {};
  const field = (cls, label, key) => h('input', { class: `in ${cls}`, 'aria-label': named ? `${label} for ${featureName(row)}` : label, placeholder: label, value: m[key] || '', maxlength: key === 'label' ? 80 : 400, onfocus,
    onchange: e => { if ((marks[rowKey(row)]?.[key] || '') !== e.target.value.trim()) setMark(row, { [key]: e.target.value.trim() }); },
    onkeydown: e => { if (e.key === 'Enter') e.target.blur(); } });
  return [field('label', 'Label', 'label'), field('note', 'Note', 'note')];
}

// ---------- the two views ----------
function pager(container, list, from, make) {
  let next = from;
  const sentinel = h('div', { class: 'more-rows' });
  const add = () => {
    const start = next, part = list.rows.slice(next, next + PAGE);
    next += part.length;
    sentinel.before(...part.flatMap((r, k) => {
      const i = start + k, el = make(r), g = groupAt(r);
      // the last member of a batch closes its box, so a lone feature listed next doesn't read as part of it
      if (g && groupAt(list.rows[i + 1] ?? -1) !== g) el.classList.add('grp-last');
      return [groupHead(list, i), el].filter(Boolean);
    }));
    if (next >= list.rows.length) io.disconnect();
  };
  const io = new IntersectionObserver(es => { if (es.some(e => e.isIntersecting)) add(); }, { root: container, rootMargin: '600px' });
  container.append(sentinel);
  return { add, observe: () => io.observe(sentinel), upTo: n => { while (next < Math.min(n, list.rows.length)) add(); } };
}
// Related checked features are read together. The first row of a group in the list gets a heading that shows every
// member's decision, including members the Undecided/Kept/Dropped filter hides, so it's clear which are done.
const groupAt = r => { const b = state.lens === 'audit' && r >= 0 ? batchOf.get(rowKey(r)) : null; return b && b.length > 1 ? b : null; };
function groupHead(list, i) {
  const g = groupAt(list.rows[i]);
  if (!g || (i > 0 && groupAt(list.rows[i - 1]) === g)) return null;
  const ds = g.map(k => Core.decisionOf(marks, k)), done = ds.filter(d => d !== 'undecided').length;
  return h('div', { class: 'gh grp' }, h('span', {}, `${g.length} related`),
    h('span', { class: 'n' }, done ? `${done} of ${g.length} decided` : 'none decided'),
    h('span', { class: 'marks' }, g.map((k, j) => h('span', { class: `dm ${ds[j] === 'undecided' ? '' : ds[j]}`, title: `${featureName(t.rowOf.get(k))}: ${ds[j]}`, 'aria-hidden': 'true' }))));
}
function railRow(list, r, current) {
  const row = shown(r), d = decisionAt(r), aud = auditFor(row);
  const s = h('span', { class: 's' }, marks[rowKey(row)]?.label ? h('span', { class: 'tag' }, marks[rowKey(row)].label) : null, '…');
  const el = h('button', { type: 'button', class: `lrow${d === 'dropped' ? ' dropped' : ''}${groupAt(r) ? ' in-grp' : ''}`, 'aria-current': current ? 'true' : null, 'data-row': r,
    onclick: () => go({ cur: rowKey(row) }, { replace: true }) },
    dot(d),
    h('span', { class: 't' }, `Feature ${t.cols.latent_id[row]}`), h('span', { class: 'm' }, `layer ${t.layer[row]}`), s);
  withExamples(row, ex => { if (ex.length) s.lastChild.replaceWith(ex[0][1]); });
  return el;
}
function centreStrips(root) {
  for (const s of root.querySelectorAll('.strip')) {
    const c = s.querySelector('[aria-pressed=true]');
    if (c && s.scrollWidth > s.clientWidth) s.scrollLeft = c.offsetLeft - s.offsetLeft - s.clientWidth / 2;
  }
}
function renderDetail(app, list, i, cur, keep) {
  app.className = 'app detail';
  const rail = h('aside', { class: 'rail', 'aria-label': 'Features' });
  const pages = pager(rail, list, 0, r => railRow(list, r, r === list.rows[i]));
  pages.upTo(Math.max(PAGE, i + 1));
  const main = h('main', { class: 'main' });
  let drawn = null; // the keys of the batch on screen
  const draw = row => { drawn = batchFor(rowKey(row)); main.replaceChildren(batchView(row, view.list.masks)); };
  // Within the batch on screen, moving only changes which band is current: the page stays where it is.
  const focusBand = () => {
    for (const el of main.querySelectorAll('.fband')) {
      const on = el.dataset.key === state.cur;
      if ((el.getAttribute('aria-current') === 'true') === on) continue;
      if (on) el.setAttribute('aria-current', 'true'); else el.removeAttribute('aria-current');
      el.querySelector('.band-head').replaceWith(bandHead(t.rowOf.get(el.dataset.key)));
    }
    const el = main.querySelector('.fband[aria-current=true]');
    if (el && main.querySelector('.fband') !== el) el.scrollIntoView({ block: 'nearest' });
  };
  draw(cur);
  app.replaceChildren(rail, main);
  pages.observe();
  if (keep) rail.scrollTop = keep.rail;
  rail.querySelector('[aria-current=true]')?.scrollIntoView({ block: 'nearest' });
  const read = () => main.querySelector('.read');
  if (keep && keep.drawn && drawn.join() === keep.drawn.join()) read().scrollTop = keep.read;
  focusBand();
  view.scroll = () => ({ rail: rail.scrollTop, read: read().scrollTop, drawn });
  view.swap = (j, row) => {
    pages.upTo(j + 1);
    markCurrent(rail, view.list, j);
    if (!drawn.includes(rowKey(row))) draw(row);
    focusBand();
  };
}
let panelOpen = true;
function surveyRow(list, r, current) {
  const row = shown(r), d = decisionAt(r), aud = auditFor(row);
  const lines = h('ol', {});
  withExamples(row, ex => lines.replaceChildren(...ex.slice(0, 3).map(([act, text]) =>
    h('li', {}, h('span', { class: 'z' }, two(act)), h('span', { class: 'x' }, text)))));
  const pick = () => { panelOpen = true; go({ cur: rowKey(row) }, { replace: true }); };
  return h('div', { role: 'button', tabindex: 0, class: `trow${d === 'dropped' ? ' dropped' : ''}${groupAt(r) ? ' in-grp' : ''}`, 'aria-current': current ? 'true' : null, 'data-row': r,
    onclick: pick, onkeydown: e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pick(); } } },
    h('div', { class: 'who' }, d === 'undecided' ? null : h('span', { class: `dm ${d}`, 'aria-label': d === 'kept' ? 'Kept' : 'Dropped' }),
      h('span', { class: 't' }, `Feature ${t.cols.latent_id[row]}`), h('span', { class: 'm' }, `layer ${t.layer[row]}`),
      h('span', { class: 'm' }, aud ? `${int(aud.n_z10)} strong · ${aud.hi_groups ?? '?'} groups` : `${int(t.cols.fire_count[row])} sentences · ${int(t.cols.n_groups[row])} groups`)),
    lines);
}
function surveyPanel(app, cur, masks) {
  // Training examples, then unseen sentences: the same two columns as Detail, stacked, and no numbers.
  return h('aside', { class: 'panel', 'aria-label': featureName(cur) },
    h('div', { class: 'ph' }, h('div', { class: 'row' }, head(cur), h('button', { type: 'button', class: 'btn plain close', onclick: () => { panelOpen = false; app.classList.remove('open'); } }, 'Close')), strip(cur)),
    h('div', { class: 'body' },
      h('section', { class: 'band' }, h('h3', {}, term('Training examples'), ' ', h('span', {}, 'strongest first')), trainingColumn(cur, masks)),
      h('section', { class: 'band' }, h('h3', {}, term('Unseen sentences'), ' ', h('span', {}, 'spread across its strong matches')), unseenFor(cur))),
    h('div', { class: 'pf', 'data-main-flow': true }, decideButtons(cur), undoButton()));
}
function renderSurvey(app, list, i, cur, keep) {
  app.className = `app survey${panelOpen ? ' open' : ''}`;
  const rows = h('section', { class: 'list', 'aria-label': 'Features' });
  const pages = pager(rows, list, 0, r => surveyRow(list, r, r === list.rows[i]));
  pages.upTo(Math.max(PAGE, i + 1));
  let panel = surveyPanel(app, cur, list.masks);
  app.replaceChildren(rows, panel);
  pages.observe();
  centreStrips(app);
  if (keep) rows.scrollTop = keep.rows;
  rows.querySelector('[aria-current=true]')?.scrollIntoView({ block: 'nearest' });
  view.scroll = () => ({ rows: rows.scrollTop });
  view.swap = (j, row) => {
    app.classList.toggle('open', panelOpen);
    pages.upTo(j + 1);
    markCurrent(rows, view.list, j);
    const next = surveyPanel(app, row, view.list.masks);
    panel.replaceWith(next);
    panel = next;
    centreStrips(next);
  };
}

// ---------- actions ----------
function move(step) {
  const { list, index } = view || {};
  if (!list || !list.rows.length) return;
  const j = Math.max(0, Math.min(list.rows.length - 1, index + step));
  panelOpen = true;
  go({ cur: rowKey(shown(list.rows[j])) }, { replace: true });
}
// `row` is the feature whose Keep or Drop was pressed; the keys pass the current one. Only deciding the current
// feature moves on, to the next undecided one, as a labelling tool does. Another band's buttons leave the place alone.
function decide(decision, row = view?.cur) {
  const { list, index } = view || {};
  if (row === null || row === undefined) return;
  const key = rowKey(row), prev = marks[key] ? { ...marks[key] } : null;
  const next = (prev?.decision || '') === decision ? '' : decision;
  // pick up a label or note still being typed in this feature's own fields
  const box = document.querySelector(`.fband[data-key="${key}"]`);
  const label = box?.querySelector('.label'), note = box?.querySelector('.note');
  const patch = { decision: next };
  if (label) patch.label = label.value.trim();
  if (note) patch.note = note.value.trim();
  setMark(row, patch);
  undoStack.push({ key, row, prev, next });
  if (undoStack.length > 200) undoStack.shift();
  let target = null;
  if (next && key === state.cur && list) {
    const at = list.rows.findIndex(r => rowKey(shown(r)) === key);
    const after = list.rows.slice((at < 0 ? index : at) + 1).find(r => decisionAt(r) === 'undecided');
    if (after !== undefined) target = shown(after);
  }
  if (target !== null && rowKey(target) !== state.cur) go({ cur: rowKey(target) }, { replace: true }); else renderFeatures();
}
function undo() {
  const last = undoStack.pop();
  if (!last) return;
  marksVersion++;
  if (last.prev) marks = { ...marks, [last.key]: last.prev }; else { marks = { ...marks }; delete marks[last.key]; }
  changed();
  const decision = state.decision === 'all' || state.decision === (last.prev?.decision || 'undecided') ? state.decision : 'all';
  if (hrefFor({ cur: last.key, decision }) === location.hash) renderFeatures(); else go({ cur: last.key, decision }, { replace: true });
}

// ---------- panels, menus and keys ----------
function openHelp(entry) {
  $('help').hidden = false;
  $('help-btn').setAttribute('aria-expanded', 'true');
  for (const d of document.querySelectorAll('.glossary .hit')) d.classList.remove('hit');
  if (entry) { const d = $(entry); d.classList.add('hit'); d.scrollIntoView({ block: 'start' }); }
}
function closeHelp() { $('help').hidden = true; $('help-btn').setAttribute('aria-expanded', 'false'); }
function closePops() {
  for (const [b, p] of [[$('view-btn'), $('view-menu')], [$('filters-btn'), $('filters')]]) { p.hidden = true; b.setAttribute('aria-expanded', 'false'); }
}
function togglePop(btn, pop, draw) {
  const open = pop.hidden;
  closePops();
  if (open) { if (draw) draw(); pop.hidden = false; btn.setAttribute('aria-expanded', 'true'); }
}
function wire() {
  $('list').addEventListener('change', e => go({ lens: e.target.value, sort: 'lens', cur: '' }));
  for (const b of $('views').querySelectorAll('button')) b.addEventListener('click', () => go({ view: b.dataset.value }, { replace: true }));
  let timer;
  $('q').addEventListener('input', () => { clearTimeout(timer); timer = setTimeout(() => go({ q: $('q').value.trim() ? $('q').value : '' }, { replace: true }), 250); });
  $('re').addEventListener('click', () => go({ re: !state.re }, { replace: true }));
  $('filters-btn').addEventListener('click', () => togglePop($('filters-btn'), $('filters'), drawFilters));
  $('view-btn').addEventListener('click', () => togglePop($('view-btn'), $('view-menu')));
  $('help-btn').addEventListener('click', () => ($('help').hidden ? openHelp() : closeHelp()));
  $('help-close').addEventListener('click', closeHelp);
  document.addEventListener('click', e => {
    const tm = e.target.closest('.term');
    if (tm) { e.preventDefault(); openHelp(tm.dataset.entry); return; }
    if (!e.target.closest('.pop-wrap')) closePops();
  });
  const blur = on => { document.body.classList.toggle('blur', on); $('blur').setAttribute('aria-pressed', on); try { localStorage.setItem('slopscope-blur', on ? '1' : ''); } catch (_) { /* best effort */ } };
  $('blur').addEventListener('click', () => blur($('blur').getAttribute('aria-pressed') !== 'true'));
  try { blur(!!localStorage.getItem('slopscope-blur')); } catch (_) { /* best effort */ }

  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      if (editing()) { document.activeElement.blur(); return; }
      if (!$('help').hidden) return closeHelp();
      if (!$('filters').hidden || !$('view-menu').hidden) return closePops();
      if (state.view === 'survey' && panelOpen && innerWidth < 1100) { panelOpen = false; $('app').classList.remove('open'); }
      return;
    }
    if (e.key === 'Enter' && e.target.classList?.contains('term')) { openHelp(e.target.dataset.entry); return; }
    if (editing() || e.ctrlKey || e.metaKey || e.altKey) return;
    if (e.key === '?') { e.preventDefault(); if ($('help').hidden) openHelp(); else closeHelp(); return; }
    if (state.tab !== 'features') return;
    const act = { j: () => move(1), k: () => move(-1), a: () => decide('kept'), x: () => decide('dropped'), u: undo,
      v: () => go({ view: state.view === 'survey' ? 'detail' : 'survey' }, { replace: true }),
      '/': () => $('q').focus() }[e.key.toLowerCase()];
    if (act) { e.preventDefault(); act(); }
  });
  addEventListener('beforeunload', e => { if (unsaved && !saved.readonly) e.preventDefault(); });
}

// ---------- Overview ----------
const CHARTS = [
  { key: 'r2', title: 'How well the SAE reconstructs the model (R²)', extreme: 'min', word: 'Lowest', show: v => v.toFixed(3), lens: 'all' },
  { key: 'alive_latents', title: 'Features that ever fire', extreme: 'min', word: 'Fewest', show: int, lens: 'all' },
  { key: 'top_enrich', title: 'More common than in reference, best feature', extreme: 'max', word: 'Highest', show: v => `${v.toFixed(1)}×`, zero: true, lens: 'enriched' },
  { key: 'top_act10', title: '10th-best strength, best feature', extreme: 'max', word: 'Highest', show: two, zero: true, lens: 'strong' },
];
let overviewDrawn = false;
function renderOverview() {
  if (overviewDrawn) return;
  overviewDrawn = true;
  const { corpus, dedupe, summaries } = overview;
  const total = k => dedupe[k] || 0;
  const tile = (label, value, title) => h('div', { title }, h('dt', {}, label), h('dd', {}, int(value)));
  $('tiles').append(
    tile('Sentences', corpus.sentences || 0, (corpus.sources || []).map(s => `${s.label}: ${int(s.sentences)}`).join('\n')),
    tile('Groups', corpus.groups || 0),
    tile('Layers', overview.layers.length),
    tile('Features', total('raw_latents')),
    tile('Found in several layers', total('multi_layer_families_len2plus')));
  $('legend').append(h('span', {}, h('i', { class: 'key' }), 'Mean over sentences'),
    ...(overview.highlight_layers.length ? [h('span', {}, h('i', { class: 'key band' }), 'Highlighted layer')] : []));
  for (const c of CHARTS) $('charts').append(chart(c));
  const link = layer => h('a', { href: Core.toHash({ ...Core.START, tab: 'features', lens: 'all', layer }) }, `Layer ${layer}`);
  $('table').append(h('table', {},
    h('thead', {}, h('tr', {}, h('th', {}, 'Layer'), ...CHARTS.map(c => h('th', {}, c.title)))),
    h('tbody', {}, ...overview.layers.map((layer, i) => h('tr', {}, h('th', { scope: 'row' }, link(layer)), ...CHARTS.map(c => h('td', {}, c.show(summaries[i][c.key] ?? 0))))))));
}
function chart(c) {
  const { layers, highlight_layers: hl, summaries } = overview;
  const series = summaries.map(s => s[c.key] ?? 0);
  const end = series.indexOf(Math[c.extreme](...series));
  const ticks = Core.ticks(c.zero ? 0 : Math.min(...series), Math.max(...series, 1e-6));
  const [lo, hi] = [ticks[0], ticks[ticks.length - 1]];
  const svg = h('svg', { tabindex: 0, role: 'img', 'aria-label': `${c.title}, by layer.` });
  const H = 200, top = 16, bottom = 24, left = 48, right = 12;
  let x, y, at = null, cross;
  function draw() {
    const W = svg.clientWidth || 480, step = (W - left - right) / Math.max(1, layers.length);
    x = i => left + step * (i + 0.5);
    y = v => top + (H - top - bottom) * (1 - (v - lo) / Math.max(1e-9, hi - lo));
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    cross = h('line', { class: 'cross', y1: top, y2: H - bottom, visibility: 'hidden' });
    const every = Math.max(1, Math.ceil(layers.length / 8));
    // the last layer gets a label unless it would sit on top of the previous one
    const last = layers.length - 1;
    const xTicks = hl.length ? hl : layers.filter((_, i) => i % every === 0 || (i === last && last % every >= every / 2));
    svg.replaceChildren(
      ...hl.map(L => h('rect', { class: 'band', x: x(layers.indexOf(L)) - step / 2, y: top, width: step, height: H - top - bottom })),
      ...ticks.flatMap(v => [h('line', { class: 'grid', x1: left, x2: W - right, y1: y(v), y2: y(v) }), h('text', { x: left - 8, y: y(v) + 4, 'text-anchor': 'end' }, ticks[1] - ticks[0] < 1 ? v.toFixed(2) : int(v))]),
      ...xTicks.map(L => h('text', { x: x(layers.indexOf(L)), y: H - 6, 'text-anchor': 'middle' }, `L${L}`)),
      cross,
      h('path', { class: 'line', d: series.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('') }),
      h('circle', { class: 'dot', r: 5, cx: x(end), cy: y(series[end]) }));
  }
  function point(i, px) {
    at = i;
    cross.setAttribute('x1', x(i)); cross.setAttribute('x2', x(i)); cross.setAttribute('visibility', 'visible');
    const box = svg.getBoundingClientRect();
    showTip(px ?? box.left + x(i), box.top + top, [h('div', {}, h('b', {}, `Layer ${layers[i]}`)), h('div', {}, h('i', { class: 'key' }), h('b', {}, c.show(series[i]))), h('div', {}, h('span', {}, 'Click to see its features'))]);
  }
  const open = () => { if (at !== null) location.hash = Core.toHash({ ...Core.START, tab: 'features', layer: layers[at], lens: c.lens }); };
  const leave = () => { at = null; cross.setAttribute('visibility', 'hidden'); hideTip(); };
  const locate = e => {
    const box = svg.getBoundingClientRect(), step = (box.width - left - right) / Math.max(1, layers.length);
    point(Math.max(0, Math.min(layers.length - 1, Math.floor((e.clientX - box.left - left) / step))), e.clientX);
  };
  svg.addEventListener('pointermove', locate);
  svg.addEventListener('pointerleave', leave);
  svg.addEventListener('blur', leave);
  svg.addEventListener('click', e => { locate(e); open(); });
  new ResizeObserver(draw).observe(svg);
  return h('section', { class: 'chart' }, h('h2', {}, c.title), h('p', {}, `${c.word} ${c.show(series[end])} at layer ${layers[end]}`), svg);
}
function showTip(px, py, content) {
  const tip = $('tip');
  tip.replaceChildren(...content);
  tip.hidden = false;
  tip.style.left = `${Math.min(px + 16, innerWidth - tip.offsetWidth - 8)}px`;
  tip.style.top = `${Math.max(8, py)}px`;
}
function hideTip() { $('tip').hidden = true; }

// ---------- start ----------
(async () => {
  try { overview = await getJSON('data/overview.json', { cache: 'no-store' }); } catch (_) {
    $('boot').textContent = "The run's data couldn't be loaded. Restart slopscope review and reload this page.";
    return;
  }
  if (overview.has_audit) {
    try {
      const aud = await getJSON(`data/audit.json?v=${overview.build_id}`, { cache: 'no-store' });
      auditByLatent = aud.by_latent;
      probeCount = aud.summary.n_probe_sents ?? 0;
      redpen = aud.summary.redpen || null;
    } catch (_) { overview.has_audit = false; }
  }
  await loadReview();
  $('boot').hidden = true;
  wire();
  drawSave();
  addEventListener('hashchange', route);
  if (!location.hash) history.replaceState(null, '', Core.toHash({ ...Core.START, tab: 'features', lens: defaultLens() }));
  route();
})();
