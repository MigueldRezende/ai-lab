/* Data Lab: bring your own data, train on it, and test models on different data. */
const MAX_ROWS = 4000, MAX_PARSE = 20000, MAX_VOCAB = 300, MAX_CATS = 20, MAX_CLASSES = 40, IMG = 16, MAX_IMAGES = 1500;

const DL = {
  datasets: [],
  selId: store.get('ailab.dl.sel.v1', null),
  setups: store.get('ailab.dl.setups.v1', {}),
  cfg: store.get('ailab.dl.cfg.v1', { hidden: [{ units: 16, act: 'relu' }], optimizer: 'adam', lr: 0.01, epochs: 60, batchSize: 32, l2: 0 }),
  hiddenExamples: new Set(store.get('ailab.dl.hiddenEx.v1', [])),
  runs: store.get('ailab.dl.runs.v1', []),
  models: new Map(), // run id -> { net, pipe, K } for models trained this session
  T: null, lastRun: null, shape: null,
  checked: new Set(), merge: new Set(), delArmed: null,
};
let dRaf = 0, dInitPromise = null;

/* ---------- Browser database for uploaded datasets ---------- */
const idb = (() => {
  let dbp;
  const db = () => (dbp ||= new Promise((res, rej) => {
    const r = indexedDB.open('ailab', 1);
    r.onupgradeneeded = () => r.result.createObjectStore('datasets', { keyPath: 'id' });
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  }));
  const tx = async (mode, fn) => {
    const d = await db();
    return new Promise((res, rej) => { const t = d.transaction('datasets', mode), q = fn(t.objectStore('datasets')); t.oncomplete = () => res(q?.result); t.onerror = () => rej(t.error); });
  };
  return {
    all: async () => { try { return (await tx('readonly', (s) => s.getAll())) || []; } catch { return []; } },
    put: async (v) => { try { await tx('readwrite', (s) => s.put(v)); return true; } catch { return false; } },
    del: async (id) => { try { await tx('readwrite', (s) => s.delete(id)); } catch {} },
  };
})();

/* ---------- Helpers ---------- */
const dMean = (a) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
const dStd = (a) => { const m = dMean(a); return Math.sqrt(dMean(a.map((v) => (v - m) ** 2))); };
const fmtS = (v, t) => (v == null || !isFinite(v) ? '–' : t === 'reg' ? v.toFixed(3) : pct(v));
const scoreName = (t) => (t === 'reg' ? 'R²' : 'accuracy');
const STOP = new Set('the a an and or of to in on for with is are was were be been it its this that these those i you we they he she my our your their at as by from so am do did has have had me us them then than there here which who what'.split(' '));
const tokens = (s) => String(s ?? '').toLowerCase().match(/[a-z0-9']+/g) || [];
const cur = () => DL.datasets.find((d) => d.id === DL.selId);
const col = (ds, name) => ds.columns.find((c) => c.name === name);
const kindLabel = { table: 'Table', images: 'Images', text: 'Text files' };
function shuffleInPlace(a, g) { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(g() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; }

/* ---------- Example datasets (synthetic, generated the same way every time) ---------- */
function exampleDatasets() {
  const gauss = (g) => { let u = 0; while (!u) u = g(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * g()); };
  const cl = (v, a, b) => Math.max(a, Math.min(b, v)), rd = (v) => Math.round(v * 10) / 10;
  function students(n, seed, B) {
    const g = Engine.rng(seed), rows = [];
    for (let i = 0; i < n; i++) {
      const hours = cl((B ? 6 : 9) + gauss(g) * 3.5, 0, 25), sleep = cl(7.2 + gauss(g) * 1.1, 4, 10);
      const att = cl((B ? 70 : 86) + gauss(g) * (B ? 14 : 8), 30, 100), prior = cl(70 + gauss(g) * 10, 40, 100), tut = g() < (B ? 0.5 : 0.2);
      const score = cl(62 + 2 * (hours - 9) - 2.2 * (sleep - 7.5) ** 2 + 0.3 * (att - 80) + 0.4 * (prior - 70) + (tut ? (B ? 14 : 3) : 0) + gauss(g) * 6, 0, 100);
      rows.push({ hours_studied: rd(hours), sleep_hours: rd(sleep), attendance_pct: Math.round(att), prior_grade: Math.round(prior), tutoring: tut ? 'yes' : 'no', final_score: Math.round(score), result: score >= 60 ? 'pass' : 'fail' });
    }
    return rows;
  }
  function feedback(n, seed) {
    const g = Engine.rng(seed), pick = (a) => a[Math.floor(g() * a.length)];
    const topics = ['the lectures', 'the labs', 'the homework sets', 'the quizzes', 'the projects', 'the class sessions', 'the readings', 'the group activities', 'the teaching assistants', 'the study guides'];
    const phr = {
      positive: ['were really clear', 'were fun', 'helped me a lot', 'made everything click', 'were well organized', 'kept me motivated', 'were excellent', 'were super helpful'],
      negative: ['were confusing', 'felt rushed', 'were way too hard', 'were boring', 'did not help at all', 'were badly organized', 'were frustrating', 'were a waste of time'],
      neutral: ['were okay', 'were fine', 'were about what I expected', 'were average', 'were neither good nor bad', 'were pretty standard'],
    };
    const starts = ['', 'Honestly', 'Overall', 'I think', 'For me', 'This term', 'To be fair'], ends = ['.', '!', ' most weeks.', ' this semester.'];
    const rows = [], classes = Object.keys(phr);
    for (let i = 0; i < n; i++) {
      const c = classes[i % 3], st = pick(starts);
      let s = `${st ? st + ', ' : ''}${pick(topics)} ${pick(phr[c])}`;
      if (g() < 0.3) s += ` and ${pick(topics)} ${pick(phr[c])}`;
      s = s[0].toUpperCase() + s.slice(1) + pick(ends);
      rows.push({ comment: s, sentiment: g() < 0.04 ? pick(classes) : c });
    }
    return rows;
  }
  const stu = ['hours_studied', 'sleep_hours', 'attendance_pct', 'prior_grade', 'tutoring'];
  const mk = (id, name, rows, setup, note) => ({ id, name, source: 'example', kind: 'table', rows, columns: inferColumns(rows, Object.keys(rows[0])), defaultSetup: setup, note, createdAt: 0 });
  return [
    mk('ex-school-a', 'Student outcomes, School A', students(400, 101, false), { target: 'result', features: stu },
      'Synthetic example data. Predict whether a student passes from their study habits. final_score is ignored by default because it gives the answer away.'),
    mk('ex-school-b', 'Student outcomes, School B', students(300, 202, true), { target: 'result', features: stu },
      'Synthetic example data from a different school: less study time, lower attendance, and tutoring matters much more. Train on School A, then test that model here.'),
    mk('ex-feedback', 'Course feedback', feedback(360, 303), { target: 'sentiment', features: ['comment'] },
      'Synthetic example data. Classify written course comments as positive, negative or neutral using the words they contain.'),
  ];
}

/* ---------- Parsing ---------- */
function inferColumns(rows, names) {
  return names.map((name) => {
    const vals = rows.map((r) => r[name]).filter((v) => v !== '' && v != null);
    const nums = vals.filter((v) => String(v).trim() !== '' && isFinite(+v));
    const uniq = new Set(vals.map(String)).size;
    const avgLen = vals.reduce((s, v) => s + String(v).length, 0) / Math.max(1, vals.length);
    let type = 'category';
    if (vals.length && nums.length >= vals.length * 0.95) type = 'number';
    else if (avgLen > 25 && uniq > Math.min(50, vals.length * 0.3)) type = 'text';
    return { name, type, unique: uniq, missing: rows.length - vals.length };
  });
}
function parseDelimited(text) {
  const first = text.slice(0, 5000).split(/\r?\n/)[0];
  const delim = [',', '\t', ';', '|'].map((d) => [d, first.split(d).length]).sort((a, b) => b[1] - a[1])[0][0];
  const out = []; let row = [], field = '', inQ = false;
  for (let i = 0; i < text.length && out.length <= MAX_PARSE; i++) {
    const c = text[i];
    if (inQ) {
      if (c === '"') { if (text[i + 1] === '"') { field += '"'; i++; } else inQ = false; } else field += c;
    } else if (c === '"' && field === '') inQ = true;
    else if (c === delim) { row.push(field); field = ''; }
    else if (c === '\n') { row.push(field); out.push(row); row = []; field = ''; }
    else if (c !== '\r') field += c;
  }
  if (field !== '' || row.length) { row.push(field); out.push(row); }
  const rowsRaw = out.filter((r) => r.some((v) => v.trim() !== ''));
  if (rowsRaw.length < 2) throw new Error('The file needs a header row and at least one data row.');
  const seen = new Set();
  const header = rowsRaw[0].map((h, i) => { let n = h.trim() || `column_${i + 1}`; while (seen.has(n)) n += '_2'; seen.add(n); return n; });
  return { names: header, rows: rowsRaw.slice(1).map((r) => Object.fromEntries(header.map((h, i) => [h, (r[i] ?? '').trim()]))) };
}
function parseJSON(text) {
  let data = JSON.parse(text);
  if (!Array.isArray(data)) data = Object.values(data).find(Array.isArray);
  if (!Array.isArray(data) || !data.length || typeof data[0] !== 'object') throw new Error('JSON must be a list of objects, for example [{"age": 31, "label": "yes"}, ...].');
  data = data.slice(0, MAX_PARSE);
  const names = [...new Set(data.slice(0, 200).flatMap((o) => Object.keys(o)))];
  const rows = data.map((o) => Object.fromEntries(names.map((n) => { const v = o[n]; return [n, v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : v]; })));
  return { names, rows };
}
function labelFor(f) {
  const parts = (f.webkitRelativePath || '').split('/');
  if (parts.length >= 3) return parts[parts.length - 2];
  return f.name.replace(/\.[^.]+$/, '').split(/[_\-\s.]|\d/)[0].toLowerCase() || 'unlabeled';
}
const rootName = (files) => (files[0]?.webkitRelativePath || '').split('/')[0] || '';
const stripExt = (n) => n.replace(/\.[^.]+$/, '');
function newDataset(name, kind, rows, columns, defaultSetup, note) {
  return { id: 'ds-' + Date.now().toString(36) + Math.random().toString(36).slice(2, 6), name, source: 'upload', kind, rows, columns, defaultSetup, note, createdAt: Date.now() };
}
async function tableDataset(f) {
  const text = await f.text();
  const { names, rows } = /\.json$/i.test(f.name) ? parseJSON(text) : parseDelimited(text);
  if (rows.length < 5) throw new Error(`${f.name} has fewer than 5 rows. Add more data to train on.`);
  const note = rows.length >= MAX_PARSE ? `Large file: only the first ${MAX_PARSE.toLocaleString()} rows were loaded.` : '';
  return newDataset(stripExt(f.name), 'table', rows, inferColumns(rows, names), null, note);
}
async function imageDataset(files) {
  const list = files.slice(0, MAX_IMAGES), cv = document.createElement('canvas');
  cv.width = cv.height = IMG;
  const ctx = cv.getContext('2d', { willReadFrequently: true }), rows = [];
  for (let n = 0; n < list.length; n++) {
    const f = list[n];
    try {
      const bmp = await createImageBitmap(f), s = Math.min(bmp.width, bmp.height);
      ctx.fillStyle = '#ffffff'; ctx.fillRect(0, 0, IMG, IMG);
      ctx.drawImage(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s, 0, 0, IMG, IMG);
      bmp.close?.();
      const d = ctx.getImageData(0, 0, IMG, IMG).data, px = new Array(IMG * IMG);
      for (let k = 0; k < px.length; k++) px[k] = Math.round(0.299 * d[k * 4] + 0.587 * d[k * 4 + 1] + 0.114 * d[k * 4 + 2]);
      rows.push({ label: labelFor(f), image: px });
    } catch { /* skip unreadable image */ }
    if ((n + 1) % 100 === 0) toast(`Reading images: ${n + 1} of ${list.length}`);
  }
  if (rows.length < 4) throw new Error('Could not read enough images. Use PNG, JPG, GIF or WebP files.');
  const labels = new Set(rows.map((r) => r.label));
  if (labels.size < 2) throw new Error('Every image got the same label. Put each class in its own subfolder (for example cats/ and dogs/), then choose the folder that contains them.');
  const note = `${rows.length} images, shrunk to ${IMG}×${IMG} grayscale. Labels come from subfolder names.${files.length > MAX_IMAGES ? ` Only the first ${MAX_IMAGES} were used.` : ''}`;
  return newDataset(rootName(files) || 'Images', 'images', rows,
    [{ ...inferColumns(rows, ['label'])[0] }, { name: 'image', type: 'image', unique: rows.length, missing: 0 }],
    { target: 'label', features: ['image'] }, note);
}
async function textDataset(files) {
  const rows = [];
  for (const f of files.slice(0, 3000)) rows.push({ label: labelFor(f), text: (await f.text()).slice(0, 20000) });
  if (new Set(rows.map((r) => r.label)).size < 2) throw new Error('Every file got the same label. Put each class of text files in its own subfolder, then choose the folder that contains them.');
  const columns = inferColumns(rows, ['label', 'text']); columns[1].type = 'text';
  return newDataset(rootName(files) || 'Text files', 'text', rows, columns, { target: 'label', features: ['text'] }, `${rows.length} text files. Labels come from subfolder names.`);
}
async function handleFiles(fileList) {
  const files = [...fileList].filter((f) => !f.name.startsWith('.'));
  if (!files.length) return;
  const isImg = (f) => /^image\//.test(f.type) || /\.(png|jpe?g|gif|webp|bmp)$/i.test(f.name);
  const folderish = files.some((f) => (f.webkitRelativePath || '').split('/').length > 2);
  const imgs = files.filter(isImg), texts = files.filter((f) => /\.(txt|md)$/i.test(f.name));
  const tables = files.filter((f) => /\.(csv|tsv|json)$/i.test(f.name) || (!folderish && /\.txt$/i.test(f.name) && texts.length === 1));
  const created = [], errors = [];
  if (imgs.length >= 2) { try { created.push(await imageDataset(imgs)); } catch (e) { errors.push(e.message); } }
  else if (texts.length >= 2 && folderish) { try { created.push(await textDataset(texts)); } catch (e) { errors.push(e.message); } }
  for (const f of tables) { try { created.push(await tableDataset(f)); } catch (e) { errors.push(`${f.name}: ${e.message}`); } }
  if (!created.length) { toast(errors[0] || 'No usable files found. Upload CSV, TSV or JSON tables, or a folder of images or .txt files with one subfolder per label.'); return; }
  for (const ds of created) {
    if (!(await idb.put(ds))) errors.push(`${ds.name} is loaded for now but could not be saved in this browser, so it will be gone after a reload.`);
    DL.datasets.push(ds);
  }
  selectDataset(created[created.length - 1].id);
  toast(errors.length ? errors[0] : `Added ${created.map((d) => d.name).join(', ')}.`);
}

/* ---------- Setup: which columns are features and which is the target ---------- */
function defaultSetupFor(ds) {
  if (ds.defaultSetup) return { target: ds.defaultSetup.target, features: [...ds.defaultSetup.features], testPct: 20, targetAs: null };
  const cols = ds.columns;
  const t = cols.find((c) => /^(label|labels|target|class|y|outcome|result|category|species|sentiment)$/i.test(c.name))
    || [...cols].reverse().find((c) => c.type === 'category' || c.type === 'number') || cols[cols.length - 1];
  const features = cols.filter((c) => c !== t && !/^(id|index|_id|row)$|_id$/i.test(c.name) && !(c.type === 'category' && c.unique >= ds.rows.length * 0.9)).map((c) => c.name);
  return { target: t.name, features, testPct: 20, targetAs: null };
}
function setupFor(ds) { return (DL.setups[ds.id] ||= defaultSetupFor(ds)); }
function saveSetups() { store.set('ailab.dl.setups.v1', DL.setups); }
function taskFor(ds, setup) {
  const c = col(ds, setup.target);
  if (!c) return 'multi';
  if (setup.targetAs && c.type === 'number') return setup.targetAs;
  return c.type === 'number' && c.unique > 12 ? 'reg' : 'multi';
}

/* ---------- Turning rows into numbers ---------- */
function fitPipeline(ds, setup, task, train, all) {
  const parts = [], names = [];
  for (const name of setup.features) {
    const c = col(ds, name);
    if (!c || name === setup.target) continue;
    if (c.type === 'number') {
      const v = train.map((r) => parseFloat(r[name])).filter(isFinite), m = dMean(v), sd = dStd(v) || 1;
      parts.push({ n: 1, f: (r, out, o) => { const x = parseFloat(r[name]); out[o] = isFinite(x) ? (x - m) / sd : 0; } });
      names.push(name);
    } else if (c.type === 'category') {
      const counts = new Map();
      for (const r of train) { const v = String(r[name] ?? ''); if (v) counts.set(v, (counts.get(v) || 0) + 1); }
      const cats = [...counts].sort((a, b) => b[1] - a[1]).slice(0, MAX_CATS).map((e) => e[0]), map = new Map(cats.map((v, i) => [v, i]));
      parts.push({ n: cats.length, f: (r, out, o) => { const i = map.get(String(r[name] ?? '')); if (i != null) out[o + i] = 1; } });
      names.push(...cats.map((v) => `${name}=${v}`));
    } else if (c.type === 'text') {
      const df = new Map();
      for (const r of train) for (const t of new Set(tokens(r[name]))) if (!STOP.has(t)) df.set(t, (df.get(t) || 0) + 1);
      let vocab = [...df].filter((e) => e[1] >= 2);
      if (vocab.length < 5) vocab = [...df];
      vocab = vocab.sort((a, b) => b[1] - a[1]).slice(0, MAX_VOCAB).map((e) => e[0]);
      const map = new Map(vocab.map((w, i) => [w, i]));
      parts.push({ n: vocab.length, f: (r, out, o) => { for (const t of new Set(tokens(r[name]))) { const i = map.get(t); if (i != null) out[o + i] = 1; } } });
      names.push(...vocab.map((w) => `"${w}"`));
    } else if (c.type === 'image') {
      const L = IMG * IMG;
      parts.push({ n: L, f: (r, out, o) => { const px = r[name]; if (px) for (let k = 0; k < L; k++) out[o + k] = px[k] / 255; } });
      names.push(`${L} pixels`);
    }
  }
  const nF = parts.reduce((s, p) => s + p.n, 0);
  if (!nF) throw new Error('The chosen feature columns produced no inputs. Mark at least one column as a feature.');
  const x = (r) => { const out = new Float64Array(nF); let o = 0; for (const p of parts) { p.f(r, out, o); o += p.n; } return out; };
  let y, classes = null, yMean = 0, yStd = 1;
  if (task === 'reg') {
    const v = train.map((r) => parseFloat(r[setup.target])).filter(isFinite);
    yMean = dMean(v); yStd = dStd(v) || 1;
    y = (r) => (parseFloat(r[setup.target]) - yMean) / yStd;
  } else {
    classes = [...new Set(all.map((r) => String(r[setup.target])))].sort();
    if (classes.length < 2) throw new Error(`The target column "${setup.target}" has only one value. A model needs at least two classes to learn from.`);
    if (classes.length > MAX_CLASSES) throw new Error(`"${setup.target}" has ${classes.length} different values, and classification supports up to ${MAX_CLASSES}. If it is a number, set "Treat target as" to Number.`);
    const cm = new Map(classes.map((c, i) => [c, i]));
    y = (r) => cm.get(String(r[setup.target])) ?? -1;
  }
  return { x, y, nF, names, classes, yMean, yStd, task, features: setup.features.filter((n) => n !== setup.target), target: setup.target };
}
function usableRows(rows, setup, task) {
  return rows.filter((r) => { const v = r[setup.target]; return v !== '' && v != null && (task !== 'reg' || isFinite(parseFloat(v))); });
}
function splitRows(ds, setup, task) {
  const rows = shuffleInPlace(usableRows(ds.rows, setup, task).slice(), Engine.rng(1234));
  if (rows.length < 10) throw new Error('Need at least 10 rows that have a value in the target column.');
  let note = '';
  if (rows.length > MAX_ROWS) { note = `Using a random ${MAX_ROWS.toLocaleString()} of ${rows.length.toLocaleString()} rows to keep training fast.`; rows.length = MAX_ROWS; }
  const nTest = Math.max(2, Math.round((rows.length * setup.testPct) / 100));
  return { all: rows, test: rows.slice(0, nTest), train: rows.slice(nTest), note };
}
function prepare(ds, setup) {
  const task = taskFor(ds, setup), sp = splitRows(ds, setup, task);
  if (!setup.features.filter((f) => f !== setup.target).length) throw new Error('Mark at least one column as a feature.');
  const pipe = fitPipeline(ds, setup, task, sp.train, sp.all);
  return { task, pipe, Xtr: sp.train.map(pipe.x), Ytr: sp.train.map(pipe.y), Xte: sp.test.map(pipe.x), Yte: sp.test.map(pipe.y), note: sp.note, nTrain: sp.train.length, nTest: sp.test.length };
}
function computeShape() {
  const ds = cur(); if (!ds) { DL.shape = null; return; }
  const setup = setupFor(ds), task = taskFor(ds, setup);
  try {
    if (!setup.features.filter((f) => f !== setup.target).length) throw new Error('Mark at least one column as a feature.');
    const sp = splitRows(ds, setup, task), pipe = fitPipeline(ds, setup, task, sp.train.slice(0, 1500), sp.all);
    DL.shape = { task, nF: pipe.nF, K: task === 'multi' ? pipe.classes.length : 1, classes: pipe.classes, nTrain: sp.train.length, nTest: sp.test.length, note: sp.note };
  } catch (e) { DL.shape = { task, error: e.message }; }
}

/* ---------- Library ---------- */
async function initDataLab() {
  return (dInitPromise ||= (async () => {
    // Show the examples immediately; uploaded datasets join once browser storage answers.
    DL.datasets = exampleDatasets().filter((d) => !DL.hiddenExamples.has(d.id));
    const render = () => {
      if (!cur()) DL.selId = DL.datasets[0]?.id || null;
      computeShape(); renderLibrary(); renderDetail(); dRenderBuilder(); dRenderResults(); dRenderRuns(); dButtons();
    };
    render();
    const stored = await Promise.race([idb.all(), new Promise((res) => setTimeout(() => res(null), 2000))]);
    if (stored?.length) { DL.datasets.push(...stored.sort((a, b) => a.createdAt - b.createdAt)); render(); }
  })());
}
function selectDataset(id) {
  if (DL.T?.running) dStop(false);
  DL.selId = id; store.set('ailab.dl.sel.v1', id);
  DL.T = null; DL.lastRun = null; DL.delArmed = null;
  computeShape(); renderLibrary(); renderDetail(); dRenderResults(); dRenderRuns(); dButtons();
}
function renderLibrary() {
  const hiddenEx = DL.hiddenExamples.size;
  $('dsList').innerHTML = (DL.datasets.length ? DL.datasets.map((d) => {
    const labels = d.kind === 'table' ? `${d.columns.length} columns` : `${col(d, 'label')?.unique ?? '?'} labels`;
    const src = d.source === 'example' ? 'Example' : d.source === 'merged' ? 'Merged' : 'Yours';
    return `<div class="ds-item" aria-current="${d.id === DL.selId}">
      <input type="checkbox" data-merge="${d.id}" ${DL.merge.has(d.id) ? 'checked' : ''} aria-label="Select ${esc(d.name)} for merging">
      <button class="ds-open" data-ds="${d.id}"><span class="ds-name">${esc(d.name)}<span class="src">${src}</span></span><span class="ds-meta">${d.rows.length.toLocaleString()} rows · ${kindLabel[d.kind]} · ${labels}</span></button>
    </div>`;
  }).join('') : '<div class="lib-note">No datasets yet. Drop a file above to start.</div>')
    + (hiddenEx ? `<button class="btn small ghost" id="restoreEx">Restore ${hiddenEx} example dataset${hiddenEx > 1 ? 's' : ''}</button>` : '');
  $('mergeBtn').hidden = DL.merge.size < 2;
  $('mergeBtn').textContent = `Merge ${DL.merge.size} checked into one dataset`;
}

/* ---------- Dataset detail ---------- */
function summarize(ds, c) {
  const vals = ds.rows.map((r) => r[c.name]).filter((v) => v !== '' && v != null);
  const miss = c.missing ? `, ${c.missing} missing` : '';
  if (c.type === 'number') { const n = vals.map(Number); let lo = Infinity, hi = -Infinity; for (const v of n) { if (v < lo) lo = v; if (v > hi) hi = v; } return `${+lo.toFixed(2)} to ${+hi.toFixed(2)}${miss}`; }
  if (c.type === 'category') { const u = [...new Set(vals.map(String))]; return `${u.length} values: ${u.slice(0, 4).map(esc).join(', ')}${u.length > 4 ? '…' : ''}${miss}`; }
  if (c.type === 'image') return `${IMG}×${IMG} grayscale pixels`;
  return `Free text, about ${Math.round(dMean(vals.map((v) => tokens(v).length)))} words each${miss}`;
}
function renderDetail() {
  const ds = cur(), el = $('dsDetail');
  if (!ds) { el.innerHTML = `<div class="label">Data Lab</div><h1>Add a dataset</h1><p>Drop a CSV, TSV or JSON file, or a folder of images or text files, into the panel on the left.</p>`; return; }
  const setup = setupFor(ds), task = taskFor(ds, setup), tc = col(ds, setup.target), sh = DL.shape;
  const role = (c) => (c.name === setup.target ? 'target' : setup.features.includes(c.name) ? 'feature' : 'ignore');
  const src = ds.source === 'example' ? 'Example' : ds.source === 'merged' ? 'Merged' : 'Yours';
  let taskText;
  if (sh?.error) taskText = `<span class="pill bad">Can't train yet</span> ${esc(sh.error)}`;
  else if (task === 'reg') taskText = `<b>Regression:</b> predict the number in <b>${esc(setup.target)}</b>. Scored with R² (1.0 is perfect, 0 is no better than guessing the average).`;
  else taskText = `<b>Classification:</b> predict <b>${esc(setup.target)}</b>, one of ${sh.K} classes (${sh.classes.slice(0, 6).map(esc).join(', ')}${sh.K > 6 ? '…' : ''}). Guessing at random would score about ${pct(1 / sh.K)}.`;
  el.innerHTML = `<div class="label">Dataset · ${kindLabel[ds.kind]}</div>
    <div class="ds-title"><h1>${esc(ds.name)}</h1><span class="src">${src}</span>
      <div class="ds-actions"><button class="btn small ghost danger" id="dsDelete">${ds.source === 'example' ? 'Hide' : 'Delete'}</button></div></div>
    <p>${esc(ds.note || '')} ${ds.rows.length.toLocaleString()} rows, ${ds.columns.length} columns.</p>
    <div class="table-wrap"><table class="col-table"><thead><tr><th>Column</th><th>Type</th><th>Use as</th><th>Values</th></tr></thead><tbody>
      ${ds.columns.map((c) => `<tr class="role-${role(c)}"><td><b>${esc(c.name)}</b></td><td><span class="type-chip">${c.type}</span></td>
        <td><select data-role="${esc(c.name)}" aria-label="Use ${esc(c.name)} as">
          <option value="feature" ${role(c) === 'feature' ? 'selected' : ''}>Feature (input)</option>
          <option value="target" ${role(c) === 'target' ? 'selected' : ''} ${c.type === 'text' || c.type === 'image' ? 'disabled' : ''}>Target (predict)</option>
          <option value="ignore" ${role(c) === 'ignore' ? 'selected' : ''}>Ignore</option></select></td>
        <td>${summarize(ds, c)}</td></tr>`).join('')}
    </tbody></table></div>
    <div class="task-row">
      <div class="task-summary">${taskText}</div>
      ${tc?.type === 'number' ? `<label class="field"><span>Treat target as</span><select id="dTargetAs"><option value="">Automatic</option><option value="reg" ${setup.targetAs === 'reg' ? 'selected' : ''}>Number (regression)</option><option value="multi" ${setup.targetAs === 'multi' ? 'selected' : ''}>Categories</option></select></label>` : ''}
      <label class="field"><span>Held out for testing</span><select id="dTestPct">${[10, 20, 30, 50].map((p) => `<option value="${p}" ${p === setup.testPct ? 'selected' : ''}>${p}% of rows</option>`).join('')}</select></label>
    </div>
    <details class="hint" open><summary>Preview</summary>${renderPreview(ds)}</details>`;
  $('dRowNote').textContent = sh && !sh.error ? `${sh.nTrain.toLocaleString()} rows to train, ${sh.nTest.toLocaleString()} to test, ${sh.nF.toLocaleString()} inputs${sh.note ? '. ' + sh.note : ''}` : '';
  if (ds.kind === 'images') drawThumbs(ds);
}
function renderPreview(ds) {
  if (ds.kind === 'images') {
    const sample = shuffleInPlace(ds.rows.map((_, i) => i), Engine.rng(5)).slice(0, 24);
    return `<div class="thumbs" style="margin-top:8px">${sample.map((i) => `<div class="thumb"><canvas width="${IMG}" height="${IMG}" data-thumb="${i}"></canvas><span>${esc(ds.rows[i].label)}</span></div>`).join('')}</div>`;
  }
  const cols = ds.columns.slice(0, 10), rows = ds.rows.slice(0, 6);
  return `<div class="table-wrap" style="margin-top:8px"><table class="preview"><thead><tr>${cols.map((c) => `<th>${esc(c.name)}</th>`).join('')}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${cols.map((c) => `<td title="${esc(String(r[c.name]).slice(0, 300))}">${esc(String(r[c.name]).slice(0, 80))}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function drawThumbs(ds) {
  document.querySelectorAll('[data-thumb]').forEach((cv) => {
    const px = ds.rows[+cv.dataset.thumb].image, ctx = cv.getContext('2d'), img = ctx.createImageData(IMG, IMG);
    for (let k = 0; k < px.length; k++) { img.data[k * 4] = img.data[k * 4 + 1] = img.data[k * 4 + 2] = px[k]; img.data[k * 4 + 3] = 255; }
    ctx.putImageData(img, 0, 0);
  });
}
function setupChanged() {
  saveSetups();
  if (DL.T && !DL.T.running) DL.T = null;
  computeShape(); renderDetail(); dRenderResults(); dRenderRuns(); dButtons();
}

/* ---------- Model builder ---------- */
function saveCfg() { store.set('ailab.dl.cfg.v1', DL.cfg); }
function dRenderBuilder() {
  const c = DL.cfg;
  $('dLayers').innerHTML = c.hidden.length ? c.hidden.map((h, i) => `
    <div class="layer">
      <span class="layer-name">Layer ${i + 1}</span>
      <span class="stepper"><button data-dec="${i}" aria-label="Fewer neurons">−</button><output>${h.units}</output><button data-inc="${i}" aria-label="More neurons">+</button></span>
      <span class="unit-label">neurons</span>
      <select data-act="${i}" aria-label="Activation for layer ${i + 1}">${['relu', 'tanh', 'sigmoid', 'linear'].map((a) => `<option ${a === h.act ? 'selected' : ''}>${a}</option>`).join('')}</select>
      <button class="btn small ghost remove" data-rm="${i}" aria-label="Remove layer ${i + 1}">Remove</button>
    </div>`).join('') : '<div class="empty-layers">No hidden layers. This is a linear model (logistic or linear regression), a good baseline to beat.</div>';
  $('dAddLayer').disabled = c.hidden.length >= 6;
  $('dOptimizer').value = c.optimizer;
  $('dLr').value = String(c.lr);
  $('dEpochs').value = c.epochs;
  $('dBatch').value = String(c.batchSize);
  $('dL2').value = String(c.l2);
  if (!DL.T) dRenderTiles();
}
function dCfgChanged() { saveCfg(); dRenderBuilder(); if (DL.T && !DL.T.running) { DL.T = null; dButtons(); dRenderResults(); } }
function dDescribe(c) {
  const arch = c.hidden.length ? c.hidden.map((h) => h.units).join('×') + ' ' + [...new Set(c.hidden.map((h) => h.act))].join('/') : 'linear';
  return `${arch} · ${c.optimizer} ${c.lr}${c.l2 ? ` · L2 ${c.l2}` : ''}`;
}

/* ---------- Training ---------- */
function dStart() {
  if (DL.T?.running) return;
  if (DL.T?.paused) { DL.T.running = true; DL.T.paused = false; DL.T.t0 = performance.now(); dButtons(); dRaf = requestAnimationFrame(dTick); return; }
  const ds = cur(); if (!ds) { toast('Add or pick a dataset first.'); return; }
  let P;
  try { P = prepare(ds, setupFor(ds)); } catch (e) { toast(e.message); return; }
  const cfg = JSON.parse(JSON.stringify(DL.cfg)), K = P.task === 'multi' ? P.pipe.classes.length : 1;
  const sizes = [P.pipe.nF, ...cfg.hidden.map((h) => h.units), K];
  DL.T = {
    ...P, cfg, ds, K, sizes, params: Engine.paramCount(sizes),
    net: Engine.createNet(sizes, [...cfg.hidden.map((h) => h.act), P.task === 'multi' ? 'softmax' : 'linear'], 42),
    epoch: 0, hist: { trainLoss: [], testLoss: [], trainScore: [], testScore: [] }, confusion: null,
    running: true, paused: false, r: Engine.rng(7), t0: performance.now(), elapsed: 0, diverged: false,
  };
  DL.lastRun = null;
  dRecord(); dButtons(); dRenderResults();
  dRaf = requestAnimationFrame(dTick);
}
function dRecord() {
  const T = DL.T, a = Engine.evaluate(T.net, T.Xtr, T.Ytr, T.task), b = Engine.evaluate(T.net, T.Xte, T.Yte, T.task, T.task === 'multi' ? T.K : 0);
  T.hist.trainLoss.push(a.loss); T.hist.testLoss.push(b.loss); T.hist.trainScore.push(a.score); T.hist.testScore.push(b.score);
  T.confusion = b.confusion;
  if (!isFinite(a.loss) || a.loss > 1e6) T.diverged = true;
}
function dTick() {
  const T = DL.T; if (!T || !T.running) return;
  const o = { optimizer: T.cfg.optimizer, lr: T.cfg.lr, batchSize: T.cfg.batchSize, l2: T.cfg.l2 }, t0 = performance.now();
  do { Engine.trainEpoch(T.net, T.Xtr, T.Ytr, o, T.r); T.epoch++; dRecord(); }
  while (performance.now() - t0 < 20 && T.epoch < T.cfg.epochs && !T.diverged);
  dRenderTiles(); dRenderEval(); dDrawLoss();
  if (T.epoch >= T.cfg.epochs || T.diverged) dFinish(); else dRaf = requestAnimationFrame(dTick);
}
function dPause() { const T = DL.T; if (!T?.running) return; T.running = false; T.paused = true; T.elapsed += performance.now() - T.t0; cancelAnimationFrame(dRaf); dButtons(); }
function dStop(save = true) {
  const T = DL.T; if (!T) return;
  cancelAnimationFrame(dRaf);
  if (save && T.epoch > 0) dFinish(); else { T.running = false; T.paused = false; dButtons(); }
}
function dFinish() {
  const T = DL.T; cancelAnimationFrame(dRaf);
  if (T.running) T.elapsed += performance.now() - T.t0;
  T.running = false; T.paused = false;
  const h = T.hist, n = h.trainLoss.length - 1;
  let bestEpoch = 0; h.testLoss.forEach((v, i) => { if (v < h.testLoss[bestEpoch]) bestEpoch = i; });
  const stride = Math.max(1, Math.ceil(h.testLoss.length / 200));
  const run = {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
    num: DL.runs.reduce((m, r) => Math.max(m, r.num), 0) + 1,
    datasetId: T.ds.id, datasetName: T.ds.name, target: T.pipe.target, task: T.task, classes: T.pipe.classes,
    features: T.pipe.features, nFeatures: T.pipe.nF, label: dDescribe(T.cfg), cfg: T.cfg,
    params: T.params, hidden: T.cfg.hidden.length, epochs: T.epoch, ms: Math.round(T.elapsed), diverged: T.diverged,
    trainLoss: h.trainLoss[n], testLoss: h.testLoss[n], trainScore: h.trainScore[n], testScore: h.testScore[n],
    gap: h.trainScore[n] - h.testScore[n], minTestLoss: h.testLoss[bestEpoch], bestEpoch,
    curve: h.testLoss.filter((_, i) => i % stride === 0).map((v) => (isFinite(v) ? +v.toPrecision(4) : null)), stride,
    confusion: T.confusion, xtests: [], at: Date.now(),
  };
  if (T.diverged) { run.testScore = run.trainScore = T.task === 'reg' ? -Infinity : 0; run.gap = 0; }
  DL.runs.push(run);
  if (DL.runs.length > 300) DL.runs = DL.runs.slice(-300);
  store.set('ailab.dl.runs.v1', DL.runs);
  if (!T.diverged) DL.models.set(run.id, { net: T.net, pipe: T.pipe, K: T.K });
  DL.lastRun = run;
  toast(`Run #${run.num} saved: test ${scoreName(run.task)} ${run.diverged ? 'n/a (diverged)' : fmtS(run.testScore, run.task)}.`);
  dButtons(); dRenderTiles(); dRenderDiagnosis(); dRenderRuns();
}
function dButtons() {
  const T = DL.T;
  $('dTrainBtn').textContent = T?.running ? '❚❚ Pause' : T?.paused ? '▶ Resume' : '▶ Train';
  $('dTrainBtn').disabled = !cur() || !!DL.shape?.error;
  $('dStopBtn').disabled = !(T && (T.running || T.paused));
}

/* ---------- Results ---------- */
function dRenderTiles() {
  const T = DL.T, h = T?.hist, last = (a) => (a && a.length ? a[a.length - 1] : null), t = T?.task || DL.shape?.task || 'multi';
  let params = '–';
  if (T) params = T.params.toLocaleString();
  else if (DL.shape && !DL.shape.error) params = Engine.paramCount([DL.shape.nF, ...DL.cfg.hidden.map((x) => x.units), DL.shape.K]).toLocaleString();
  const tiles = [
    ['Epoch', T ? `${T.epoch} / ${T.cfg.epochs}` : '–'],
    ['Train loss', fmtLoss(last(h?.trainLoss))], ['Test loss', fmtLoss(last(h?.testLoss))],
    [`Train ${scoreName(t)}`, fmtS(last(h?.trainScore), t)], [`Test ${scoreName(t)}`, fmtS(last(h?.testScore), t)],
    ['Parameters', params],
  ];
  $('dTiles').innerHTML = tiles.map(([k, v]) => `<div class="tile"><span class="label">${k}</span><b>${v}</b></div>`).join('');
}
function dRenderEval() {
  const T = DL.T, t = T?.task || DL.shape?.task || 'multi', el = $('dEval');
  $('dEvalTitle').textContent = t === 'reg' ? 'Predicted vs actual' : 'Confusion matrix';
  $('dEvalSub').textContent = t === 'reg' ? 'Test rows. Points on the diagonal are perfect.' : 'Test rows. Rows are the real answer, columns the guess.';
  if (!T) { el.innerHTML = `<div class="empty">Train a model to see ${t === 'reg' ? 'its predictions against the real values' : 'which classes it gets right and which it mixes up'}.</div>`; return; }
  if (t === 'reg') {
    if (!el.querySelector('canvas')) el.innerHTML = '<canvas class="chart" id="dScatter" style="height:260px"></canvas>';
    drawScatter(); return;
  }
  const cm = T.confusion, cls = T.pipe.classes, K = Math.min(cls.length, 12);
  const short = (s) => esc(s.length > 12 ? s.slice(0, 11) + '…' : s);
  let html = `<div class="cm-wrap"><table class="cm"><thead><tr><th></th>${cls.slice(0, K).map((c) => `<th title="${esc(c)}">${short(c)}</th>`).join('')}</tr></thead><tbody>`;
  for (let i = 0; i < K; i++) {
    const tot = cm[i].reduce((s, v) => s + v, 0) || 1;
    html += `<tr><th class="rowh" title="${esc(cls[i])}">${short(cls[i])}</th>${cm[i].slice(0, K).map((v, j) => {
      const share = Math.round((v / tot) * 70), tone = i === j ? 'var(--good)' : 'var(--bad)';
      return `<td style="background:color-mix(in srgb, ${tone} ${v ? Math.max(8, share) : 0}%, var(--surface))" title="${v} of ${tot} real ${esc(cls[i])} rows guessed as ${esc(cls[j])}">${v}</td>`;
    }).join('')}</tr>`;
  }
  html += '</tbody></table></div>';
  let worst = null;
  for (let i = 0; i < cls.length; i++) for (let j = 0; j < cls.length; j++) if (i !== j && cm[i][j] && (!worst || cm[i][j] > worst.v)) worst = { i, j, v: cm[i][j] };
  html += `<div class="cm-note">${worst ? `Most common mistake: ${worst.v} real <b>${esc(cls[worst.i])}</b> row${worst.v > 1 ? 's' : ''} guessed as <b>${esc(cls[worst.j])}</b>.` : 'No mistakes on the test rows.'}${cls.length > K ? ` Showing the first ${K} of ${cls.length} classes.` : ''}</div>`;
  el.innerHTML = html;
}
function drawScatter() {
  const T = DL.T, cv = $('dScatter'); if (!cv || !T) return;
  const { ctx, w, h } = fitCanvas(cv), un = (v) => v * T.pipe.yStd + T.pipe.yMean;
  const pts = T.Xte.map((x, i) => [un(T.Yte[i]), un(Engine.predict1(T.net, x))]);
  const all = pts.flat().filter(isFinite); let lo = Math.min(...all), hi = Math.max(...all); if (hi === lo) hi = lo + 1;
  const pad = 36, S = (v) => (v - lo) / (hi - lo);
  const X = (v) => pad + S(v) * (w - pad - 10), Y = (v) => h - pad + 10 - S(v) * (h - pad - 10);
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.strokeRect(pad, 10, w - pad - 10, h - pad);
  ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(X(lo), Y(lo)); ctx.lineTo(X(hi), Y(hi)); ctx.stroke(); ctx.setLineDash([]);
  ctx.fillStyle = C.muted; ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
  ctx.textAlign = 'center'; ctx.fillText('Actual', pad + (w - pad) / 2, h - 6);
  ctx.fillText(+lo.toPrecision(3), X(lo), h - 18); ctx.fillText(+hi.toPrecision(3), X(hi) - 10, h - 18);
  ctx.save(); ctx.translate(12, 10 + (h - pad) / 2); ctx.rotate(-Math.PI / 2); ctx.fillText('Predicted', 0, 0); ctx.restore();
  ctx.fillStyle = C.accent; ctx.globalAlpha = 0.7;
  for (const [a, p] of pts) if (isFinite(p)) { ctx.beginPath(); ctx.arc(X(a), Y(Math.max(lo, Math.min(hi, p))), 3, 0, Math.PI * 2); ctx.fill(); }
  ctx.globalAlpha = 1;
}
function dDrawLoss() {
  const T = DL.T;
  drawLines($('dLossCanvas'), T ? [{ data: T.hist.trainLoss, color: C.s1 }, { data: T.hist.testLoss, color: C.s2, dash: true }] : [], T ? T.cfg.epochs : 1, 'Press Train to watch the loss fall');
}
function dRenderDiagnosis() {
  const el = $('dDiagnosis');
  if (DL.T?.running) { el.innerHTML = '<span class="pill idle">Training</span><span>The test rows are never used for learning, only for scoring. Watch whether test loss keeps falling with training loss.</span>'; return; }
  if (!DL.lastRun) { el.innerHTML = '<span class="pill idle">Ready</span><span>Choose a target column and some features, then press Train. Start with no hidden layers as a baseline, then see if a bigger model beats it.</span>'; return; }
  const [kind, tag, msg] = diagnose(DL.lastRun, DL.lastRun.task);
  el.innerHTML = `<span class="pill ${kind}">${tag}</span><span>${msg}</span>`;
}
function dRenderResults() { dRenderTiles(); dRenderEval(); dDrawLoss(); dRenderDiagnosis(); }

/* ---------- Experiments ---------- */
function dVisibleRuns() {
  return $('dAllRuns').checked ? DL.runs : DL.runs.filter((r) => r.datasetId === DL.selId);
}
function dRenderRuns() {
  const runs = dVisibleRuns(), all = $('dAllRuns').checked, ds = cur();
  $('dExpSub').textContent = all ? 'Runs from every dataset.' : ds ? `Runs trained on "${ds.name}".` : 'Runs on the selected dataset.';
  $('dClearRuns').disabled = !runs.length;
  const colorOf = (r) => SERIES[(r.num - 1) % SERIES.length];
  if (!runs.length) {
    $('dTableWrap').innerHTML = '<div class="empty">No runs yet. Train a model and it will show up here with its scores.</div>';
    $('dInsights').innerHTML = '<li><span class="tag">Tip</span><span>Train a simple model first (no hidden layers) as a baseline. Every bigger model has to beat it to be worth the extra parameters.</span></li>';
    dDrawCompare([]); renderXTest(); return;
  }
  const ranked = [...runs].sort((a, b) => (b.testScore - a.testScore) || (a.params - b.params));
  if (![...DL.checked].some((id) => runs.some((r) => r.id === id))) DL.checked = new Set([ranked[0].id, ...runs.slice(-3).map((r) => r.id)].slice(0, 4));
  const rows = [...runs].reverse();
  $('dTableWrap').innerHTML = `<table><thead><tr><th>Compare</th><th>Run</th>${all ? '<th>Dataset</th>' : ''}<th>Predicts</th><th>Model</th><th class="num">Inputs</th><th class="num">Params</th><th class="num">Train</th><th class="num">Test</th><th class="num">Gap</th><th class="num">Epochs</th><th class="num">Time</th><th>Result</th><th></th></tr></thead><tbody>
    ${rows.map((r) => {
      const [kind, tag] = diagnose(r, r.task), best = r.id === ranked[0].id && !all;
      return `<tr class="${best ? 'best' : ''}">
        <td><input type="checkbox" data-dcmp="${r.id}" ${DL.checked.has(r.id) ? 'checked' : ''} aria-label="Compare run ${r.num}"></td>
        <td><span class="swatch" style="background:var(--${colorOf(r)})"></span>#${r.num}${best ? ' <b>best</b>' : ''}</td>
        ${all ? `<td>${esc(r.datasetName)}</td>` : ''}
        <td>${esc(r.target)}</td>
        <td class="model-desc">${esc(r.label)}</td>
        <td class="num">${r.nFeatures.toLocaleString()}</td>
        <td class="num">${r.params.toLocaleString()}</td>
        <td class="num">${r.diverged ? '–' : fmtS(r.trainScore, r.task)}</td>
        <td class="num"><b>${r.diverged ? '–' : fmtS(r.testScore, r.task)}</b></td>
        <td class="num">${r.diverged || r.task === 'reg' ? '–' : (r.gap * 100).toFixed(1) + ' pts'}</td>
        <td class="num">${r.epochs}</td>
        <td class="num">${(r.ms / 1000).toFixed(1)}s</td>
        <td><span class="pill ${kind}">${tag}</span></td>
        <td><div class="row-actions"><button class="btn small" data-dload="${r.id}">Load</button><button class="btn small ghost" data-ddel="${r.id}" aria-label="Delete run ${r.num}">Delete</button></div></td>
      </tr>`;
    }).join('')}</tbody></table>`;
  dRenderInsights(runs, ranked, all);
  dDrawCompare(runs.filter((r) => DL.checked.has(r.id)));
  renderXTest();
}
function dRenderInsights(runs, ranked, all) {
  const items = [];
  if (all) {
    items.push(['', 'All data', 'Scores from different datasets are not directly comparable. Turn off "Show runs from all datasets" to rank models on one dataset.']);
  } else {
    const ds = cur(), setup = ds ? setupFor(ds) : null;
    const same = ranked.filter((r) => setup && r.target === setup.target);
    const best = same[0];
    if (best) {
      const t = best.task;
      const base = same.filter((r) => r.hidden === 0 && !r.diverged).sort((a, b) => b.testScore - a.testScore)[0];
      items.push(['win', same.length > 1 ? 'Winner' : 'Baseline', `Run #${best.num} ${same.length > 1 ? 'wins' : 'scored'} with test ${scoreName(t)} ${fmtS(best.testScore, t)} using ${best.params.toLocaleString()} parameters (${esc(best.label)}).`]);
      if (base && base !== best) {
        const d = best.testScore - base.testScore;
        items.push(['', 'vs baseline', d > (t === 'reg' ? 0.02 : 0.02)
          ? `It beats the linear baseline (run #${base.num}, ${fmtS(base.testScore, t)}), so the hidden layers are earning their keep.`
          : `The linear baseline (run #${base.num}) scores ${fmtS(base.testScore, t)}, almost the same. The simpler model is the better choice here.`]);
      } else if (!base && same.length > 1) items.push(['', 'Next step', 'None of these runs is a linear baseline. Remove all hidden layers and train once, so you know how much the bigger models actually add.']);
      const lean = same.filter((r) => r !== best && !r.diverged && best.testScore - r.testScore <= 0.015 && r.params < best.params * 0.6).sort((a, b) => a.params - b.params)[0];
      if (lean && lean !== base) items.push(['', 'Efficient', `Run #${lean.num} is nearly as good (${fmtS(lean.testScore, t)}) with ${(best.params / Math.max(1, lean.params)).toFixed(1)}× fewer parameters.`]);
      const over = same.filter((r) => !r.diverged && r.task !== 'reg' && r.gap > 0.07).sort((a, b) => b.gap - a.gap)[0];
      if (over) items.push(['', 'Overfit', `Run #${over.num} scored ${pct(over.trainScore)} on training rows but ${pct(over.testScore)} on test rows. Try L2, fewer neurons, or fewer epochs.`]);
      if (setup && ranked.some((r) => r.target !== setup.target)) items.push(['', 'Note', `Some runs predict a different column than "${esc(setup.target)}". They are left out of this ranking.`]);
    }
  }
  const xs = runs.flatMap((r) => (r.xtests || []).map((x) => ({ r, x }))).sort((a, b) => b.x.at - a.x.at).slice(0, 3);
  for (const { r, x } of xs) {
    const d = r.testScore - x.score, t = r.task;
    items.push([d > 0.08 ? '' : 'win', 'Other data', d > 0.08
      ? `Run #${r.num} dropped from ${fmtS(r.testScore, t)} on ${esc(r.datasetName)} to ${fmtS(x.score, t)} on ${esc(x.datasetName)}. Its training data did not cover what the new data looks like.`
      : `Run #${r.num} held up on ${esc(x.datasetName)}: ${fmtS(x.score, t)} versus ${fmtS(r.testScore, t)} on its own test rows.`]);
  }
  $('dInsights').innerHTML = items.map(([cls, tag, msg]) => `<li class="${cls}"><span class="tag">${tag}</span><span>${msg}</span></li>`).join('');
}
function dDrawCompare(runs) {
  const maxX = Math.max(1, ...runs.map((r) => (r.curve.length - 1) * r.stride));
  drawLines($('dCompareCanvas'), runs.map((r) => ({ data: r.curve.map((v) => (v == null ? Infinity : v)), color: C[SERIES[(r.num - 1) % SERIES.length]], stride: r.stride })), maxX, 'Check runs in the table to compare their test loss');
  $('dCompareLegend').innerHTML = runs.map((r) => `<span><i class="line" style="background:var(--${SERIES[(r.num - 1) % SERIES.length]})"></i>#${r.num}</span>`).join('');
}
function dLoadRun(id) {
  const r = DL.runs.find((x) => x.id === id); if (!r) return;
  if (DL.T?.running) dStop(false);
  DL.cfg = JSON.parse(JSON.stringify(r.cfg)); saveCfg();
  const ds = DL.datasets.find((d) => d.id === r.datasetId);
  if (ds) {
    const s = setupFor(ds);
    if (col(ds, r.target)) { s.target = r.target; s.features = r.features.filter((f) => col(ds, f)); saveSetups(); }
    if (ds.id !== DL.selId) selectDataset(ds.id); else { DL.T = null; computeShape(); renderDetail(); dRenderResults(); dButtons(); }
  }
  dRenderBuilder();
  toast(`Loaded the settings from run #${r.num}. Change something and train again.`);
}

/* ---------- Test a trained model on different data ---------- */
function renderXTest() {
  const avail = DL.runs.filter((r) => DL.models.has(r.id)).reverse();
  const prevM = $('xModel').value, prevD = $('xData').value;
  $('xModel').innerHTML = avail.length
    ? avail.map((r) => `<option value="${r.id}">#${r.num} · ${esc(r.datasetName)} · predicts ${esc(r.target)} · ${fmtS(r.testScore, r.task)}</option>`).join('')
    : '<option value="">Train a model first (models are kept until you reload)</option>';
  if (avail.some((r) => r.id === prevM)) $('xModel').value = prevM;
  const m = DL.runs.find((r) => r.id === $('xModel').value);
  $('xData').innerHTML = DL.datasets.map((d) => `<option value="${d.id}">${esc(d.name)}${m && d.id === m.datasetId ? ' (its own data)' : ''}</option>`).join('');
  if (DL.xDataChosen && DL.datasets.some((d) => d.id === prevD)) $('xData').value = prevD;
  else if (m) { const other = DL.datasets.find((d) => d.id !== m.datasetId && col(d, m.target)); if (other) $('xData').value = other.id; }
  $('xRun').disabled = !avail.length;
  const done = DL.runs.flatMap((r) => (r.xtests || []).map((x) => ({ r, x }))).sort((a, b) => b.x.at - a.x.at).slice(0, 8);
  $('xResults').innerHTML = done.map(({ r, x }) => {
    const t = r.task, d = r.testScore - x.score, drop = t === 'reg' ? d.toFixed(3) : (d * 100).toFixed(1) + ' points';
    const verdict = x.sameData ? ['', 'Same data', 'This includes the rows it trained on, so the score is optimistic.']
      : d > 0.08 ? ['', 'Dropped', `Down ${drop}. The new data differs from what it learned. Try training on a merged dataset that includes both.`]
      : d > 0.03 ? ['', 'Slipped', `Down ${drop}. Mostly carries over, with some loss.`]
      : ['win', 'Held up', 'It carries over well to this data.'];
    return `<li class="${verdict[0]}"><span class="tag">${verdict[1]}</span><span>Run #${r.num} (trained on ${esc(r.datasetName)}, ${fmtS(r.testScore, t)} on its own test rows) scored <b>${fmtS(x.score, t)}</b> on ${esc(x.datasetName)} (${x.n.toLocaleString()} rows${x.skipped ? `, ${x.skipped} skipped because their label was never seen in training` : ''}). ${verdict[2]}</span></li>`;
  }).join('');
}
function runXTest() {
  const r = DL.runs.find((x) => x.id === $('xModel').value), m = r && DL.models.get(r.id), ds = DL.datasets.find((d) => d.id === $('xData').value);
  if (!r || !m || !ds) { toast('Pick a model and a dataset.'); return; }
  const missing = [...m.pipe.features, m.pipe.target].filter((n) => !col(ds, n));
  if (missing.length) { toast(`${ds.name} is missing the column${missing.length > 1 ? 's' : ''} ${missing.map((n) => `"${n}"`).join(', ')} that this model needs.`); return; }
  let rows = usableRows(ds.rows, { target: m.pipe.target }, r.task);
  if (rows.length > MAX_ROWS * 2) rows = rows.slice(0, MAX_ROWS * 2);
  let X = rows.map(m.pipe.x), Y = rows.map(m.pipe.y), skipped = 0;
  if (r.task === 'multi') { const keep = Y.map((y) => y >= 0); skipped = keep.filter((k) => !k).length; X = X.filter((_, i) => keep[i]); Y = Y.filter((_, i) => keep[i]); }
  if (!X.length) { toast('None of the rows have labels this model knows.'); return; }
  const res = Engine.evaluate(m.net, X, Y, r.task);
  r.xtests = r.xtests || [];
  r.xtests.push({ datasetId: ds.id, datasetName: ds.name, score: res.score, n: X.length, skipped, sameData: ds.id === r.datasetId, at: Date.now() });
  store.set('ailab.dl.runs.v1', DL.runs);
  dRenderRuns();
}

/* ---------- Merge datasets ---------- */
async function mergeChecked() {
  const list = DL.datasets.filter((d) => DL.merge.has(d.id));
  if (list.length < 2) return;
  const common = list[0].columns.map((c) => c.name).filter((n) => list.every((d) => col(d, n)));
  if (!common.length) { toast('These datasets share no column names, so they cannot be merged.'); return; }
  const rows = list.flatMap((d) => d.rows.map((r) => ({ ...Object.fromEntries(common.map((n) => [n, r[n]])), source_dataset: d.name })));
  const columns = [...inferColumns(rows, common).map((c, i) => (list[0].columns.find((x) => x.name === common[i]).type === 'image' ? { ...c, type: 'image' } : c)),
    { name: 'source_dataset', type: 'category', unique: list.length, missing: 0 }];
  const s0 = setupFor(list[0]);
  const setup = { target: common.includes(s0.target) ? s0.target : common[common.length - 1], features: s0.features.filter((f) => common.includes(f)) };
  const kind = list.every((d) => d.kind === list[0].kind) ? list[0].kind : 'table';
  const ds = newDataset(list.map((d) => d.name).join(' + '), kind, rows, columns, setup, `Merged from ${list.length} datasets on their ${common.length} shared columns. source_dataset records where each row came from and is ignored by default.`);
  ds.source = 'merged';
  const saved = await idb.put(ds);
  DL.datasets.push(ds); DL.merge.clear();
  selectDataset(ds.id);
  toast(saved ? `Created ${ds.name}.` : `Created ${ds.name}, but it could not be saved in this browser and will be gone after a reload.`);
}

/* ---------- Events ---------- */
function dataRedraw() { dRenderTiles(); dRenderEval(); dDrawLoss(); dRenderRuns(); }

$('pickFiles').onclick = () => $('fileInput').click();
$('pickFolder').onclick = () => $('folderInput').click();
$('fileInput').onchange = (e) => { handleFiles(e.target.files); e.target.value = ''; };
$('folderInput').onchange = (e) => { handleFiles(e.target.files); e.target.value = ''; };
const dz = $('dropZone');
dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('over'); handleFiles(e.dataTransfer.files); });

$('dsList').addEventListener('click', (e) => {
  const b = e.target.closest('[data-ds]'); if (b) { if (b.dataset.ds !== DL.selId) selectDataset(b.dataset.ds); return; }
  if (e.target.id === 'restoreEx') { DL.hiddenExamples.clear(); store.set('ailab.dl.hiddenEx.v1', []); const ex = exampleDatasets().filter((d) => !DL.datasets.some((x) => x.id === d.id)); DL.datasets.unshift(...ex); renderLibrary(); }
});
$('dsList').addEventListener('change', (e) => { const id = e.target.dataset.merge; if (!id) return; e.target.checked ? DL.merge.add(id) : DL.merge.delete(id); renderLibrary(); });
$('mergeBtn').onclick = mergeChecked;

$('dsDetail').addEventListener('change', (e) => {
  const ds = cur(); if (!ds) return;
  const s = setupFor(ds), name = e.target.dataset.role;
  if (name != null) {
    const v = e.target.value;
    s.features = s.features.filter((f) => f !== name);
    if (v === 'target') { s.target = name; s.targetAs = null; }
    else { if (s.target === name) { const alt = ds.columns.find((c) => c.name !== name && (c.type === 'category' || c.type === 'number') && !s.features.includes(c.name)) || ds.columns.find((c) => c.name !== name && c.type !== 'text' && c.type !== 'image'); s.target = alt ? alt.name : name; s.features = s.features.filter((f) => f !== s.target); } if (v === 'feature') s.features.push(name); }
    s.features = ds.columns.map((c) => c.name).filter((n) => s.features.includes(n));
  }
  if (e.target.id === 'dTargetAs') s.targetAs = e.target.value || null;
  if (e.target.id === 'dTestPct') s.testPct = +e.target.value;
  setupChanged();
});
$('dsDetail').addEventListener('click', async (e) => {
  if (e.target.id !== 'dsDelete') return;
  const ds = cur(); if (!ds) return;
  if (DL.delArmed !== ds.id) { DL.delArmed = ds.id; e.target.textContent = 'Click again to confirm'; setTimeout(() => { if (DL.delArmed === ds.id) { DL.delArmed = null; renderDetail(); } }, 3000); return; }
  DL.delArmed = null;
  if (ds.source === 'example') { DL.hiddenExamples.add(ds.id); store.set('ailab.dl.hiddenEx.v1', [...DL.hiddenExamples]); }
  else await idb.del(ds.id);
  DL.datasets = DL.datasets.filter((d) => d.id !== ds.id); DL.merge.delete(ds.id); delete DL.setups[ds.id]; saveSetups();
  selectDataset(DL.datasets[0]?.id || null);
});

$('dLayers').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  const H = DL.cfg.hidden;
  if (b.dataset.inc != null) { const h = H[+b.dataset.inc]; h.units = Math.min(64, h.units + (h.units >= 8 ? 4 : 1)); }
  else if (b.dataset.dec != null) { const h = H[+b.dataset.dec]; h.units = Math.max(1, h.units - (h.units > 8 ? 4 : 1)); }
  else if (b.dataset.rm != null) H.splice(+b.dataset.rm, 1);
  else return;
  dCfgChanged();
});
$('dLayers').addEventListener('change', (e) => { if (e.target.dataset.act != null) { DL.cfg.hidden[+e.target.dataset.act].act = e.target.value; dCfgChanged(); } });
$('dAddLayer').onclick = () => { const p = DL.cfg.hidden[DL.cfg.hidden.length - 1]; DL.cfg.hidden.push({ units: p ? p.units : 16, act: p ? p.act : 'relu' }); dCfgChanged(); };
$('dOptimizer').onchange = (e) => { DL.cfg.optimizer = e.target.value; dCfgChanged(); };
$('dLr').onchange = (e) => { DL.cfg.lr = +e.target.value; dCfgChanged(); };
$('dEpochs').onchange = (e) => { DL.cfg.epochs = Math.max(1, Math.min(2000, Math.round(+e.target.value) || 60)); dCfgChanged(); };
$('dBatch').onchange = (e) => { DL.cfg.batchSize = e.target.value === 'full' ? 'full' : +e.target.value; dCfgChanged(); };
$('dL2').onchange = (e) => { DL.cfg.l2 = +e.target.value; dCfgChanged(); };
$('dTrainBtn').onclick = () => { if (DL.T?.running) dPause(); else dStart(); };
$('dStopBtn').onclick = () => dStop(true);

$('dAllRuns').onchange = dRenderRuns;
$('dTableWrap').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.dload) dLoadRun(b.dataset.dload);
  if (b.dataset.ddel) { DL.runs = DL.runs.filter((r) => r.id !== b.dataset.ddel); DL.models.delete(b.dataset.ddel); DL.checked.delete(b.dataset.ddel); store.set('ailab.dl.runs.v1', DL.runs); dRenderRuns(); }
});
$('dTableWrap').addEventListener('change', (e) => { const id = e.target.dataset.dcmp; if (!id) return; e.target.checked ? DL.checked.add(id) : DL.checked.delete(id); dRenderRuns(); });
let dClearArmed = 0;
$('dClearRuns').onclick = () => {
  const b = $('dClearRuns');
  if (!dClearArmed) { b.textContent = 'Click again to clear'; dClearArmed = setTimeout(() => { dClearArmed = 0; b.textContent = 'Clear runs'; }, 3000); return; }
  clearTimeout(dClearArmed); dClearArmed = 0; b.textContent = 'Clear runs';
  const ids = new Set(dVisibleRuns().map((r) => r.id));
  DL.runs = DL.runs.filter((r) => !ids.has(r.id)); ids.forEach((id) => DL.models.delete(id));
  store.set('ailab.dl.runs.v1', DL.runs); DL.lastRun = null; dRenderRuns(); dRenderDiagnosis();
};
$('xModel').onchange = () => { DL.xDataChosen = false; renderXTest(); };
$('xData').onchange = () => { DL.xDataChosen = true; };
$('xRun').onclick = runXTest;
