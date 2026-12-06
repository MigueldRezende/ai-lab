/* ---------- Content ---------- */
const FEATS = {
  cls: [
    { key: 'x', expr: 'x', label: 'x', f: (x) => x },
    { key: 'y', expr: 'y', label: 'y', f: (x, y) => y },
    { key: 'x2', expr: 'x*x', label: 'x²', f: (x) => x * x },
    { key: 'y2', expr: 'y*y', label: 'y²', f: (x, y) => y * y },
    { key: 'xy', expr: 'x*y', label: 'x·y', f: (x, y) => x * y },
    { key: 'sinx', expr: 'Math.sin(3*x)', label: 'sin(3x)', f: (x) => Math.sin(3 * x) },
    { key: 'siny', expr: 'Math.sin(3*y)', label: 'sin(3y)', f: (x, y) => Math.sin(3 * y) },
  ],
  reg: [
    { key: 'x', expr: 'x', label: 'x', f: (x) => x },
    { key: 'x2', expr: 'x*x', label: 'x²', f: (x) => x * x },
    { key: 'x3', expr: 'x*x*x', label: 'x³', f: (x) => x * x * x },
  ],
};
const LRS = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1];

const LESSONS = [
  {
    id: 'line', title: 'Draw the Line', concept: 'Logistic regression',
    data: { kind: 'blobs', task: 'cls', nTrain: 160, nTest: 80, noise: 0.24, seed: 7 },
    story: 'Two clusters of sensor readings: orange machines failed, teal machines kept running. A model with no hidden layers can only draw one straight boundary. Is a straight line enough here?',
    goal: { text: 'Reach 95% test accuracy with zero hidden layers.', check: (r) => r.testScore >= 0.95 && r.hidden === 0 },
    hint: 'Delete every hidden layer. A single output neuron already draws a straight line. If it learns slowly, raise the learning rate.',
    start: { hidden: [{ units: 4, act: 'relu' }], features: ['x', 'y'], optimizer: 'sgd', lr: 0.01, epochs: 60, batchSize: 16, l2: 0 },
  },
  {
    id: 'xor', title: 'The XOR Puzzle', concept: 'Hidden layers',
    data: { kind: 'xor', task: 'cls', nTrain: 200, nTest: 100, noise: 0.04, seed: 11 },
    story: 'Teal points sit in opposite corners. No single straight line can separate them. In 1969 this exact puzzle convinced many researchers that neural networks were a dead end, until hidden layers fixed it.',
    goal: { text: 'Reach 95% test accuracy.', check: (r) => r.testScore >= 0.95 },
    hint: 'Train the starting model first and watch it get stuck near 50%. Then add one hidden layer with 4 or more tanh neurons. Or keep zero layers and switch on the x·y feature.',
    start: { hidden: [], features: ['x', 'y'], optimizer: 'sgd', lr: 0.1, epochs: 150, batchSize: 16, l2: 0 },
  },
  {
    id: 'rings', title: 'Rings', concept: 'Feature engineering',
    data: { kind: 'circle', task: 'cls', nTrain: 200, nTest: 100, noise: 0.06, seed: 23 },
    story: 'A teal core surrounded by an orange ring. A network can learn a circle on its own, but it takes neurons. A smart choice of inputs can make the problem almost trivial.',
    goal: { text: 'Reach 95% test accuracy using at most 10 parameters.', check: (r) => r.testScore >= 0.95 && r.params <= 10 },
    hint: 'A circle is x² + y² < r². Give the model x² and y² as inputs and it only needs a straight line in that new space. That takes 3 parameters.',
    start: { hidden: [{ units: 6, act: 'relu' }], features: ['x', 'y'], optimizer: 'adam', lr: 0.03, epochs: 200, batchSize: 16, l2: 0 },
  },
  {
    id: 'spiral', title: 'Spiral Arms', concept: 'Depth and capacity',
    data: { kind: 'spiral', task: 'cls', nTrain: 300, nTest: 150, noise: 0.03, seed: 5 },
    story: 'Two interlocking spiral arms. This is the classic stress test for a classifier. Small models fail here, so you will need to decide how wide and how deep to go.',
    goal: { text: 'Reach 90% test accuracy.', check: (r) => r.testScore >= 0.9 },
    hint: 'Try two or three hidden layers of 8 to 16 tanh neurons, Adam at 0.01 to 0.03, and 500 or more epochs. Adding the sin features helps a lot.',
    start: { hidden: [{ units: 4, act: 'tanh' }], features: ['x', 'y'], optimizer: 'adam', lr: 0.03, epochs: 300, batchSize: 16, l2: 0 },
  },
  {
    id: 'moons', title: 'Noisy Moons', concept: 'Overfitting',
    data: { kind: 'moons', task: 'cls', nTrain: 50, nTest: 300, noise: 0.13, seed: 31 },
    story: 'Only 50 noisy training points. A huge network can memorize every one of them, including the noise, and then stumble on new data. The test set has 300 points the model never sees during training.',
    goal: { text: 'Reach 85% test accuracy with a train/test gap of 5 points or less.', check: (r) => r.testScore >= 0.85 && r.gap <= 0.05 },
    hint: 'The starting network has over 700 parameters for 50 points. Raise the L2 penalty to around 0.03, shrink the layers, or train for fewer epochs. Compare the runs below to see the gap close.',
    start: { hidden: [{ units: 24, act: 'relu' }, { units: 24, act: 'relu' }], features: ['x', 'y'], optimizer: 'adam', lr: 0.03, epochs: 600, batchSize: 8, l2: 0 },
  },
  {
    id: 'wave', title: 'Fit the Wave', concept: 'Regression',
    data: { kind: 'sine', task: 'reg', nTrain: 80, nTest: 80, noise: 0.08, seed: 3 },
    story: 'Now the model predicts a number instead of a class. Each dot is a measurement over time, and you want a curve that follows the signal without chasing the noise.',
    goal: { text: 'Reach a test R² of 0.95 or higher.', check: (r) => r.testScore >= 0.95 },
    hint: 'A model with no hidden layers can only draw a straight line. Add a hidden layer of 8 to 16 tanh neurons and use Adam.',
    start: { hidden: [], features: ['x'], optimizer: 'sgd', lr: 0.1, epochs: 200, batchSize: 16, l2: 0 },
  },
  {
    id: 'sandbox', title: 'Sandbox', concept: 'Free play', sandbox: true,
    data: { kind: 'spiral', task: 'cls', nTrain: 200, nTest: 100, noise: 0.05, seed: 99 },
    story: 'Pick any dataset, any amount of noise, and any model. No goal, just experiments.',
    goal: null,
    start: { hidden: [{ units: 8, act: 'tanh' }, { units: 8, act: 'tanh' }], features: ['x', 'y'], optimizer: 'adam', lr: 0.03, epochs: 300, batchSize: 16, l2: 0 },
  },
];
const DATASET_NAMES = { blobs: 'Two clusters', xor: 'XOR corners', circle: 'Rings', spiral: 'Spiral', moons: 'Moons', sine: 'Sine wave (regression)' };

/* ---------- State ---------- */
const S = {
  lessonId: 'line',
  mode: 'blocks',
  cfg: null,
  code: '',
  data: null,
  T: null,
  runs: store.get('ailab.runs.v1', []),
  passed: new Set(store.get('ailab.passed.v1', [])),
  drafts: store.get('ailab.drafts.v1', {}),
  sandbox: store.get('ailab.sandbox.v1', null),
  lastRun: null,
};
const lesson = () => LESSONS.find((l) => l.id === S.lessonId);
const dataSpec = () => (lesson().sandbox ? (S.sandbox ||= { ...lesson().data }) : lesson().data);
const task = () => dataSpec().task;
const fmtScore = (v, t = task()) => (v == null || !isFinite(v) ? '–' : t === 'cls' ? pct(v) : v.toFixed(3));

/* ---------- Config <-> code ---------- */
function featureFnFromKeys(keys, t) {
  const fs = keys.map((k) => FEATS[t].find((f) => f.key === k).f);
  return t === 'cls' ? (x, y) => fs.map((f) => f(x, y)) : (x) => fs.map((f) => f(x));
}
function featureSrc(keys, t) {
  const exprs = keys.map((k) => FEATS[t].find((f) => f.key === k).expr);
  return `${t === 'cls' ? '(x, y)' : '(x)'} => [${exprs.join(', ')}]`;
}
function cfgFromStart(st, t) {
  const keys = st.features.filter((k) => FEATS[t].some((f) => f.key === k));
  const fk = keys.length ? keys : [FEATS[t][0].key];
  return { featureKeys: fk, featureFn: featureFnFromKeys(fk, t), featureSrc: featureSrc(fk, t), hidden: st.hidden.map((h) => ({ ...h })), optimizer: st.optimizer, lr: st.lr, epochs: st.epochs, batchSize: st.batchSize, l2: st.l2 };
}
function generateCode(c) {
  const layers = c.hidden.length ? c.hidden.map((h) => `layer(${h.units}, "${h.act}");`).join('\n') : '// (no hidden layers yet)';
  const bs = c.batchSize === 'full' ? '"full"' : c.batchSize;
  return `// ${lesson().title}: build your model in code.

// What the network sees for each point
features = ${c.featureSrc};

// Hidden layers: layer(neurons, activation)
${layers}

// How it learns
train({
  optimizer: "${c.optimizer}",   // "sgd" | "momentum" | "adam"
  learningRate: ${c.lr},
  epochs: ${c.epochs},
  batchSize: ${bs},          // or "full"
  l2: ${c.l2},                  // penalty on big weights; fights overfitting
});
`;
}
function matchFeatureKeys(src, t) {
  const m = /=>\s*\[([^\]]*)\]\s*;?\s*$/.exec(src.trim());
  if (!m) return null;
  const parts = m[1].split(',').map((s) => s.replace(/\s+/g, '')).filter(Boolean);
  const keys = [];
  for (const p of parts) {
    const f = FEATS[t].find((f) => f.expr.replace(/\s+/g, '') === p);
    if (!f || keys.includes(f.key)) return null;
    keys.push(f.key);
  }
  return keys.length ? keys : null;
}
function parseCode(code, t) {
  const hidden = []; let opts = null;
  const layer = (units, activation = 'relu') => {
    if (!Number.isInteger(units) || units < 1 || units > 64) throw new Error(`layer(${units}, ...): neurons must be a whole number from 1 to 64.`);
    if (!Engine.ACTS.includes(activation)) throw new Error(`layer(${units}, "${activation}"): activation must be one of ${Engine.ACTS.map((a) => `"${a}"`).join(', ')}.`);
    if (hidden.length >= 8) throw new Error('Use at most 8 hidden layers.');
    hidden.push({ units, act: activation });
  };
  const train = (o = {}) => { opts = o; };
  let features;
  try {
    features = new Function('layer', 'train', '"use strict";\nlet features;\n' + code + '\n;return features;')(layer, train);
  } catch (e) { throw new Error(e.message); }
  if (typeof features !== 'function') throw new Error(`Set features to a function, for example:\nfeatures = ${t === 'cls' ? '(x, y) => [x, y]' : '(x) => [x]'};`);
  const sample = t === 'cls' ? features(0.3, -0.2) : features(0.3);
  if (!Array.isArray(sample) || !sample.length || sample.length > 24 || sample.some((v) => typeof v !== 'number' || !isFinite(v)))
    throw new Error('features must return an array of 1 to 24 numbers.');
  if (!opts) throw new Error('Call train({ ... }) to set the optimizer and learning rate.');
  const optimizer = opts.optimizer ?? 'adam';
  if (!['sgd', 'momentum', 'adam'].includes(optimizer)) throw new Error('optimizer must be "sgd", "momentum" or "adam".');
  const lr = opts.learningRate ?? 0.03;
  if (typeof lr !== 'number' || !(lr > 0) || lr > 10) throw new Error('learningRate must be a number between 0 and 10.');
  const epochs = opts.epochs ?? 300;
  if (!Number.isInteger(epochs) || epochs < 1 || epochs > 5000) throw new Error('epochs must be a whole number from 1 to 5000.');
  const batchSize = opts.batchSize ?? 16;
  if (batchSize !== 'full' && (!Number.isInteger(batchSize) || batchSize < 1)) throw new Error('batchSize must be a positive whole number or "full".');
  const l2 = opts.l2 ?? 0;
  if (typeof l2 !== 'number' || l2 < 0 || l2 > 1) throw new Error('l2 must be a number from 0 to 1.');
  const src = features.toString();
  return { featureKeys: matchFeatureKeys(src, t), featureFn: features, featureSrc: src, hidden, optimizer, lr, epochs, batchSize, l2 };
}
function describe(c, t = task()) {
  const arch = c.hidden.length ? c.hidden.map((h) => h.units).join('×') + ' ' + [...new Set(c.hidden.map((h) => h.act))].join('/') : 'no hidden';
  const feats = c.featureKeys ? c.featureKeys.map((k) => FEATS[t].find((f) => f.key === k).label).join(',') : 'custom';
  const reg = c.l2 ? ` · L2 ${c.l2}` : '';
  return `${arch} · [${feats}] · ${c.optimizer} ${c.lr}${reg}`;
}

/* ---------- Lesson switching ---------- */
function saveDraft() { S.drafts[S.lessonId] = { code: S.code, mode: S.mode }; store.set('ailab.drafts.v1', S.drafts); }
function loadLesson(id) {
  if (S.T?.running) stopTraining(false);
  if (S.cfg) saveDraft();
  S.lessonId = id;
  store.set('ailab.lesson.v1', id);
  S.data = Engine.makeDataset(dataSpec());
  const d = S.drafts[id];
  S.cfg = cfgFromStart(lesson().start, task());
  S.code = generateCode(S.cfg);
  if (d?.code) { try { S.cfg = parseCode(d.code, task()); S.code = d.code; } catch { /* keep start config */ } }
  S.T = null; S.lastRun = null;
  setMode(d?.mode === 'code' ? 'code' : 'blocks', true);
  renderAll();
}
function resetModelForTask() {
  S.cfg = cfgFromStart(lesson().start, task());
  S.code = generateCode(S.cfg);
  $('code').value = S.code;
}

/* ---------- Rendering: lessons + brief ---------- */
function renderLessons() {
  const n = LESSONS.filter((l) => l.goal).length, done = LESSONS.filter((l) => l.goal && S.passed.has(l.id)).length;
  $('progressText').textContent = `${done} of ${n} lessons passed`;
  $('progressFill').style.width = (done / n) * 100 + '%';
  $('lessons').innerHTML = '<div class="label">Lessons</div>' + LESSONS.map((l, i) => `
    <button class="lesson-btn ${S.passed.has(l.id) ? 'passed' : ''}" data-id="${l.id}" aria-current="${l.id === S.lessonId}">
      <span class="lesson-num">${S.passed.has(l.id) ? '✓' : l.sandbox ? '∞' : i + 1}</span>
      <span class="lesson-title">${l.title}</span><span class="lesson-concept">${l.concept}</span>
    </button>`).join('');
}
function renderBrief() {
  const l = lesson(), i = LESSONS.indexOf(l);
  let goalHtml = '';
  if (l.goal) {
    const status = S.passed.has(l.id) ? '<span class="pill good">✓ Passed</span>' : S.lastRun ? '<span class="pill warn">Not yet</span>' : '<span class="pill idle">Goal</span>';
    goalHtml = `<div class="goal"><span class="goal-text">${l.goal.text}</span>${status}</div>
      <details class="hint"><summary>Show a hint</summary><p>${l.hint}</p></details>`;
  } else {
    const sp = dataSpec();
    goalHtml = `<div class="sandbox-row">
      <label class="field"><span>Dataset</span><select id="sbKind">${Object.entries(DATASET_NAMES).map(([k, v]) => `<option value="${k}" ${k === sp.kind ? 'selected' : ''}>${v}</option>`).join('')}</select></label>
      <label class="field"><span>Noise: <b id="sbNoiseVal">${sp.noise.toFixed(2)}</b></span><input type="range" id="sbNoise" min="0" max="0.4" step="0.01" value="${sp.noise}"></label>
      <label class="field"><span>Training points</span><select id="sbN">${[30, 60, 120, 200, 400].map((n) => `<option ${n === sp.nTrain ? 'selected' : ''}>${n}</option>`).join('')}</select></label>
      <button class="btn small" id="sbShuffle">New sample</button></div>`;
  }
  $('brief').innerHTML = `<div class="label">${l.sandbox ? 'Sandbox' : `Lesson ${i + 1}`} · ${l.concept}</div>
    <h1>${l.title}</h1><p>${l.story}</p>${goalHtml}`;
  if (l.sandbox) {
    const regen = (kindChanged) => {
      if (S.T?.running) stopTraining(false);
      const prevTask = task();
      S.sandbox.kind = $('sbKind').value; S.sandbox.task = S.sandbox.kind === 'sine' ? 'reg' : 'cls';
      S.sandbox.noise = +$('sbNoise').value; S.sandbox.nTrain = +$('sbN').value; S.sandbox.nTest = Math.max(100, S.sandbox.nTrain);
      store.set('ailab.sandbox.v1', S.sandbox);
      S.data = Engine.makeDataset(S.sandbox); S.T = null; S.lastRun = null;
      if (kindChanged && prevTask !== task()) resetModelForTask();
      renderBlocks(); renderResults(); renderRuns();
    };
    $('sbKind').onchange = () => regen(true);
    $('sbNoise').oninput = () => { $('sbNoiseVal').textContent = (+$('sbNoise').value).toFixed(2); };
    $('sbNoise').onchange = () => regen(false);
    $('sbN').onchange = () => regen(false);
    $('sbShuffle').onclick = () => { S.sandbox.seed = (S.sandbox.seed + 7919) % 100000; regen(false); };
  }
}

/* ---------- Rendering: blocks ---------- */
function renderBlocks() {
  const c = S.cfg, t = task();
  $('features').innerHTML = FEATS[t].map((f) => `<label class="chip-toggle"><input type="checkbox" data-feat="${f.key}" ${c.featureKeys?.includes(f.key) ? 'checked' : ''} ${c.featureKeys ? '' : 'disabled'}><span>${f.label}</span></label>`).join('');
  $('customNote').hidden = !!c.featureKeys;
  $('layers').innerHTML = c.hidden.length ? c.hidden.map((h, i) => `
    <div class="layer">
      <span class="layer-name">Layer ${i + 1}</span>
      <span class="stepper"><button data-dec="${i}" aria-label="Fewer neurons">−</button><output>${h.units}</output><button data-inc="${i}" aria-label="More neurons">+</button></span>
      <span class="unit-label">neurons</span>
      <select data-act="${i}" aria-label="Activation for layer ${i + 1}">${Engine.ACTS.map((a) => `<option ${a === h.act ? 'selected' : ''}>${a}</option>`).join('')}</select>
      <button class="btn small ghost remove" data-rm="${i}" aria-label="Remove layer ${i + 1}">Remove</button>
    </div>`).join('') : '<div class="empty-layers">No hidden layers. Inputs connect straight to the output, so the model can only draw a straight boundary.</div>';
  $('addLayer').disabled = c.hidden.length >= 8;
  $('optimizer').value = c.optimizer;
  const lrs = LRS.includes(c.lr) ? LRS : [...LRS, c.lr].sort((a, b) => a - b);
  $('lr').innerHTML = lrs.map((v) => `<option value="${v}" ${v === c.lr ? 'selected' : ''}>${v}</option>`).join('');
  $('epochs').value = c.epochs;
  const bsOpts = ['1', '4', '8', '16', '32', 'full'];
  if (!bsOpts.includes(String(c.batchSize))) $('batch').insertAdjacentHTML('beforeend', `<option>${c.batchSize}</option>`);
  $('batch').value = String(c.batchSize);
  const l2s = [...$('l2').options].map((o) => +o.value);
  if (!l2s.includes(c.l2)) $('l2').insertAdjacentHTML('beforeend', `<option value="${c.l2}">${c.l2}</option>`);
  $('l2').value = String(c.l2);
  if (!S.T) { drawNet(); renderTiles(); }
}
function blocksChanged() {
  S.code = generateCode(S.cfg);
  $('code').value = S.code;
  renderBlocks();
  if (!S.T?.running) { S.T = null; drawNet(); renderTiles(); }
  saveDraft();
}
function setMode(m, silent) {
  if (m === S.mode && !silent) return;
  if (m === 'blocks' && S.mode === 'code' && !silent) {
    try { S.cfg = parseCode($('code').value, task()); S.code = $('code').value; setConsole('Code loaded into Blocks.', false); }
    catch (e) { setConsole(e.message, true); toast('Fix the error in your code before switching to Blocks.'); return; }
  }
  S.mode = m;
  $('tabBlocks').setAttribute('aria-selected', m === 'blocks');
  $('tabCode').setAttribute('aria-selected', m === 'code');
  $('blocksPanel').hidden = m !== 'blocks';
  $('codePanel').hidden = m !== 'code';
  $('code').value = S.code;
  if (m === 'blocks') renderBlocks();
  if (!silent) saveDraft();
}
function setConsole(msg, err) { $('console').textContent = msg; $('console').classList.toggle('error', !!err); }

/* ---------- Drawing: decision boundary / regression fit ---------- */
const grid = document.createElement('canvas');
function featurize(p, fn, t) { return t === 'cls' ? fn(p.x, p.y) : fn(p.x); }
function drawBoundary() {
  const cv = $('boundary'), { ctx, w, h } = fitCanvas(cv), t = task(), T = S.T;
  const sx = (x) => ((x + 1.1) / 2.2) * w, sy = (y) => h - ((y + 1.1) / 2.2) * h;
  ctx.clearRect(0, 0, w, h);
  ctx.fillStyle = C.sunk; ctx.fillRect(0, 0, w, h);
  if (t === 'cls') {
    if (T) {
      const R = 64; grid.width = R; grid.height = R;
      const g = grid.getContext('2d'), img = g.createImageData(R, R);
      const a = hexRgb(C.c0), b = hexRgb(C.c1), base = hexRgb(C.surface);
      for (let j = 0; j < R; j++) for (let i = 0; i < R; i++) {
        const x = -1.1 + (2.2 * (i + 0.5)) / R, y = 1.1 - (2.2 * (j + 0.5)) / R;
        const p = Engine.predict1(T.net, T.cfg.featureFn(x, y));
        const col = p >= 0.5 ? b : a, k = Math.min(1, Math.abs(p - 0.5) * 2) * 0.55, o = (j * R + i) * 4;
        for (let c = 0; c < 3; c++) img.data[o + c] = base[c] + (col[c] - base[c]) * k;
        img.data[o + 3] = 255;
      }
      g.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = true; ctx.drawImage(grid, 0, 0, w, h);
    }
    ctx.strokeStyle = C.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(sx(0), 0); ctx.lineTo(sx(0), h); ctx.moveTo(0, sy(0)); ctx.lineTo(w, sy(0)); ctx.stroke();
    const rad = Math.max(2.5, w / 110);
    for (const p of S.data.train) {
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), rad, 0, Math.PI * 2);
      ctx.fillStyle = p.label ? C.c1 : C.c0; ctx.fill(); ctx.strokeStyle = C.surface; ctx.lineWidth = 1; ctx.stroke();
    }
    if ($('showTest').checked) for (const p of S.data.test) {
      ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), rad, 0, Math.PI * 2);
      ctx.strokeStyle = p.label ? C.c1 : C.c0; ctx.lineWidth = 1.6; ctx.stroke();
    }
  } else {
    ctx.strokeStyle = C.line; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, sy(0)); ctx.lineTo(w, sy(0)); ctx.stroke();
    const rad = Math.max(2.5, w / 110);
    for (const p of S.data.train) { ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), rad, 0, Math.PI * 2); ctx.fillStyle = C.c1; ctx.fill(); }
    if ($('showTest').checked) for (const p of S.data.test) { ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), rad, 0, Math.PI * 2); ctx.strokeStyle = C.c0; ctx.lineWidth = 1.6; ctx.stroke(); }
    if (T) {
      ctx.beginPath(); ctx.strokeStyle = C.accent; ctx.lineWidth = 3; ctx.lineJoin = 'round';
      for (let i = 0; i <= 200; i++) {
        const x = -1 + (2 * i) / 200, y = Engine.predict1(T.net, T.cfg.featureFn(x));
        const Y = Math.max(-1.1, Math.min(1.1, y));
        i ? ctx.lineTo(sx(x), sy(Y)) : ctx.moveTo(sx(x), sy(Y));
      }
      ctx.stroke();
    }
  }
}
function renderVizLegend() {
  const t = task();
  $('vizTitle').textContent = t === 'cls' ? 'Decision boundary' : 'Model fit';
  $('vizLegend').innerHTML = t === 'cls'
    ? `<span><i style="background:var(--c0)"></i>Orange class</span><span><i style="background:var(--c1)"></i>Teal class</span><span><i class="ring" style="border-color:var(--muted)"></i>Test point (hidden from training)</span><span>Shading shows the model's prediction</span>`
    : `<span><i style="background:var(--c1)"></i>Training data</span><span><i class="ring" style="border-color:var(--c0)"></i>Test data</span><span><i class="line" style="background:var(--accent)"></i>Model's prediction</span>`;
}

function drawLoss() {
  const T = S.T;
  drawLines($('lossCanvas'), T ? [
    { data: T.hist.trainLoss, color: C.s1 },
    { data: T.hist.testLoss, color: C.s2, dash: true },
  ] : [], T ? T.cfg.epochs : 1, 'Press Train to watch the loss fall');
}

/* ---------- Drawing: network diagram ---------- */
function drawNet() {
  const cv = $('netCanvas'), { ctx, w, h } = fitCanvas(cv), c = S.T ? S.T.cfg : S.cfg, t = task(), net = S.T?.net;
  ctx.clearRect(0, 0, w, h);
  const nIn = net ? net.sizes[0] : (c.featureKeys ? c.featureKeys.length : (t === 'cls' ? c.featureFn(0.1, 0.1) : c.featureFn(0.1)).length);
  const sizes = [nIn, ...c.hidden.map((x) => x.units), 1], MAXN = 10;
  const shown = sizes.map((n) => Math.min(n, MAXN));
  const padX = 34, colX = (l) => padX + (l / (sizes.length - 1)) * (w - padX * 2);
  const nodeY = (l, i) => { const n = shown[l], gap = Math.min(16, (h - 24) / Math.max(1, n)); return h / 2 + (i - (n - 1) / 2) * gap; };
  let maxW = 1e-9;
  if (net) for (const ly of net.layers) for (const v of ly.W) maxW = Math.max(maxW, Math.abs(v));
  for (let l = 0; l < sizes.length - 1; l++) {
    for (let o = 0; o < shown[l + 1]; o++) for (let i = 0; i < shown[l]; i++) {
      let col = C.line, alpha = 0.9, lw = 1;
      if (net) { const v = net.layers[l].W[o * sizes[l] + i], m = Math.abs(v) / maxW; col = v >= 0 ? C.c1 : C.c0; alpha = 0.15 + 0.85 * m; lw = 0.5 + 2.5 * m; }
      ctx.globalAlpha = alpha; ctx.strokeStyle = col; ctx.lineWidth = lw;
      ctx.beginPath(); ctx.moveTo(colX(l), nodeY(l, i)); ctx.lineTo(colX(l + 1), nodeY(l + 1, o)); ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  ctx.font = '10.5px ' + getComputedStyle(document.body).fontFamily; ctx.textBaseline = 'middle';
  sizes.forEach((n, l) => {
    for (let i = 0; i < shown[l]; i++) {
      ctx.beginPath(); ctx.arc(colX(l), nodeY(l, i), 4.5, 0, Math.PI * 2);
      ctx.fillStyle = l === sizes.length - 1 ? C.accent : C.surface; ctx.fill();
      ctx.strokeStyle = l === 0 || l === sizes.length - 1 ? C.accent : C.muted; ctx.lineWidth = 1.5; ctx.stroke();
    }
    ctx.fillStyle = C.muted; ctx.textAlign = 'center';
    if (n > MAXN) ctx.fillText(`+${n - MAXN}`, colX(l), nodeY(l, shown[l] - 1) + 13);
  });
  if (c.featureKeys && !net) {
    ctx.textAlign = 'right'; ctx.fillStyle = C.muted;
    c.featureKeys.slice(0, MAXN).forEach((k, i) => ctx.fillText(FEATS[t].find((f) => f.key === k).label, colX(0) - 9, nodeY(0, i)));
  } else if (c.featureKeys && net) {
    ctx.textAlign = 'right'; ctx.fillStyle = C.muted;
    c.featureKeys.slice(0, MAXN).forEach((k, i) => ctx.fillText(FEATS[t].find((f) => f.key === k).label, colX(0) - 9, nodeY(0, i)));
  }
}

/* ---------- Tiles + diagnosis ---------- */
function currentParams() {
  const c = S.T ? S.T.cfg : S.cfg, t = task();
  try { const nIn = (t === 'cls' ? c.featureFn(0.1, 0.1) : c.featureFn(0.1)).length; return Engine.paramCount([nIn, ...c.hidden.map((h) => h.units), 1]); } catch { return 0; }
}
function renderTiles() {
  const T = S.T, h = T?.hist, last = (a) => (a && a.length ? a[a.length - 1] : null), t = task(), sl = t === 'cls' ? 'accuracy' : 'R²';
  const tiles = [
    ['Epoch', T ? `${T.epoch} / ${T.cfg.epochs}` : '–'],
    ['Train loss', fmtLoss(last(h?.trainLoss))],
    ['Test loss', fmtLoss(last(h?.testLoss))],
    [`Train ${sl}`, fmtScore(last(h?.trainScore))],
    [`Test ${sl}`, fmtScore(last(h?.testScore))],
    ['Parameters', currentParams().toLocaleString()],
  ];
  $('tiles').innerHTML = tiles.map(([k, v]) => `<div class="tile"><span class="label">${k}</span><b>${v}</b></div>`).join('');
}
function renderDiagnosis() {
  const el = $('diagnosis');
  if (S.T?.running) { el.innerHTML = `<span class="pill idle">Training</span><span>Watch the shading: it is the model's current guess for every spot on the map.</span>`; return; }
  if (!S.lastRun) { el.innerHTML = `<span class="pill idle">Ready</span><span>Press Train. After each run you will get a diagnosis here, and the run is saved below for comparison.</span>`; return; }
  const [kind, tag, msg] = diagnose(S.lastRun, S.lastRun.task);
  el.innerHTML = `<span class="pill ${kind}">${tag}</span><span>${msg}</span>`;
}
function renderResults() { renderVizLegend(); renderTiles(); drawBoundary(); drawLoss(); drawNet(); renderDiagnosis(); }

/* ---------- Training loop ---------- */
let raf = 0;
function startTraining() {
  if (S.mode === 'code') {
    try { S.cfg = parseCode($('code').value, task()); S.code = $('code').value; setConsole('Code ran. Training…', false); saveDraft(); }
    catch (e) { setConsole(e.message, true); toast('Your code has an error. See the console under the editor.'); return; }
  }
  if (S.T?.running) return;
  if (S.T && S.T.paused) { S.T.running = true; S.T.paused = false; S.T.t0 = performance.now(); setButtons(); raf = requestAnimationFrame(tick); return; }
  const cfg = S.cfg, t = task();
  const fx = (p) => featurize(p, cfg.featureFn, t);
  const T = {
    cfg, code: S.code, task: t,
    Xtr: S.data.train.map(fx), Ytr: S.data.train.map((p) => p.label),
    Xte: S.data.test.map(fx), Yte: S.data.test.map((p) => p.label),
    epoch: 0, hist: { trainLoss: [], testLoss: [], trainScore: [], testScore: [] },
    running: true, paused: false, r: Engine.rng(99), t0: performance.now(), elapsed: 0, diverged: false,
  };
  const sizes = [T.Xtr[0].length, ...cfg.hidden.map((h) => h.units), 1];
  T.net = Engine.createNet(sizes, [...cfg.hidden.map((h) => h.act), t === 'cls' ? 'sigmoid' : 'linear'], 42);
  T.params = Engine.paramCount(sizes);
  S.T = T; S.lastRun = null;
  record(T);
  setButtons(); renderDiagnosis();
  raf = requestAnimationFrame(tick);
}
function record(T) {
  const a = Engine.evaluate(T.net, T.Xtr, T.Ytr, T.task), b = Engine.evaluate(T.net, T.Xte, T.Yte, T.task);
  T.hist.trainLoss.push(a.loss); T.hist.testLoss.push(b.loss); T.hist.trainScore.push(a.score); T.hist.testScore.push(b.score);
  if (!isFinite(a.loss) || a.loss > 1e6) T.diverged = true;
}
function tick() {
  const T = S.T;
  if (!T || !T.running) return;
  const k = +$('speed').value, o = { optimizer: T.cfg.optimizer, lr: T.cfg.lr, batchSize: T.cfg.batchSize, l2: T.cfg.l2 };
  for (let i = 0; i < k && T.epoch < T.cfg.epochs && !T.diverged; i++) {
    Engine.trainEpoch(T.net, T.Xtr, T.Ytr, o, T.r);
    T.epoch++; record(T);
  }
  renderTiles(); drawBoundary(); drawLoss(); drawNet();
  if (T.epoch >= T.cfg.epochs || T.diverged) finish();
  else raf = requestAnimationFrame(tick);
}
function pauseTraining() {
  const T = S.T; if (!T?.running) return;
  T.running = false; T.paused = true; T.elapsed += performance.now() - T.t0; cancelAnimationFrame(raf); setButtons();
}
function stopTraining(save = true) {
  const T = S.T; if (!T) return;
  cancelAnimationFrame(raf);
  if (save && T.epoch > 0) finish(); else { T.running = false; T.paused = false; setButtons(); }
}
function finish() {
  const T = S.T; cancelAnimationFrame(raf);
  if (T.running) T.elapsed += performance.now() - T.t0;
  T.running = false; T.paused = false;
  const h = T.hist, n = h.trainLoss.length - 1;
  let bestEpoch = 0; h.testLoss.forEach((v, i) => { if (v < h.testLoss[bestEpoch]) bestEpoch = i; });
  const stride = Math.max(1, Math.ceil(h.testLoss.length / 200));
  const lessonRuns = S.runs.filter((r) => r.lessonId === S.lessonId);
  const run = {
    id: Date.now().toString(36) + Math.random().toString(36).slice(2, 6),
    lessonId: S.lessonId, task: T.task, num: (lessonRuns.reduce((m, r) => Math.max(m, r.num), 0) || 0) + 1,
    label: describe(T.cfg, T.task), code: T.code, params: T.params, hidden: T.cfg.hidden.length,
    epochs: T.epoch, ms: Math.round(T.elapsed), diverged: T.diverged,
    trainLoss: h.trainLoss[n], testLoss: h.testLoss[n], trainScore: h.trainScore[n], testScore: h.testScore[n],
    gap: h.trainScore[n] - h.testScore[n], minTestLoss: h.testLoss[bestEpoch], bestEpoch,
    curve: h.testLoss.filter((_, i) => i % stride === 0).map((v) => (isFinite(v) ? +v.toPrecision(4) : null)), stride,
    dataKey: JSON.stringify(dataSpec()), at: Date.now(),
  };
  if (T.diverged) { run.testScore = T.task === 'cls' ? 0.5 : -Infinity; run.trainScore = run.testScore; run.gap = 0; }
  const l = lesson();
  run.passed = !!(l.goal && !T.diverged && l.goal.check(run));
  S.runs.push(run); store.set('ailab.runs.v1', S.runs);
  S.lastRun = run;
  if (run.passed && !S.passed.has(l.id)) {
    S.passed.add(l.id); store.set('ailab.passed.v1', [...S.passed]);
    toast(`Lesson passed: ${l.title}. Run ${run.num} met the goal.`);
    renderLessons();
  } else if (l.goal && !run.passed) toast(`Run ${run.num} saved. Goal not met yet.`);
  else toast(`Run ${run.num} saved.`);
  if (S.mode === 'code') setConsole(`Run ${run.num} finished: test ${T.task === 'cls' ? 'accuracy' : 'R²'} ${fmtScore(run.testScore, T.task)}.`, false);
  setButtons(); renderBrief(); renderTiles(); renderDiagnosis(); renderRuns();
}
function setButtons() {
  const T = S.T, b = $('trainBtn');
  b.textContent = T?.running ? '❚❚ Pause' : T?.paused ? '▶ Resume' : '▶ Train';
  $('stopBtn').disabled = !(T && (T.running || T.paused));
}

/* ---------- Experiments ---------- */
function lessonRuns() {
  const key = JSON.stringify(dataSpec());
  return S.runs.filter((r) => r.lessonId === S.lessonId && (!lesson().sandbox || r.dataKey === key));
}
const better = (t) => (a, b) => (b.testScore - a.testScore) || (a.params - b.params);
let checked = new Set();
function renderRuns() {
  const runs = lessonRuns(), t = task();
  $('expSub').textContent = lesson().sandbox
    ? `Runs on this sandbox dataset (${DATASET_NAMES[dataSpec().kind]}, noise ${dataSpec().noise.toFixed(2)}, ${dataSpec().nTrain} points).`
    : `Every training run on "${lesson().title}" is saved here so you can compare them.`;
  $('clearRuns').disabled = !runs.length;
  if (!runs.length) {
    $('tableWrap').innerHTML = '<div class="empty">No runs yet. Train a model and it will show up here with its scores.</div>';
    $('insights').innerHTML = '<li><span class="tag">Tip</span><span>Change one thing at a time between runs, such as one more layer or a different learning rate. Then this panel can tell you exactly what made the difference.</span></li>';
    drawCompare([]); return;
  }
  const ranked = [...runs].sort(better(t)), best = ranked[0];
  const colorOf = new Map(runs.map((r) => [r.id, SERIES[(r.num - 1) % SERIES.length]]));
  if (![...checked].some((id) => runs.find((r) => r.id === id))) {
    checked = new Set([best.id, ...runs.slice(-3).map((r) => r.id)].slice(0, 4));
  }
  const sort = $('sortRuns').value;
  const rows = sort === 'new' ? [...runs].reverse() : sort === 'params' ? [...runs].sort((a, b) => a.params - b.params || b.testScore - a.testScore) : ranked;
  const sl = t === 'cls' ? 'acc' : 'R²';
  $('tableWrap').innerHTML = `<table><thead><tr><th>Compare</th><th>Run</th><th>Model</th><th class="num">Params</th><th class="num">Train ${sl}</th><th class="num">Test ${sl}</th><th class="num">${t === 'cls' ? 'Gap' : 'Test loss'}</th><th class="num">Epochs</th><th class="num">Time</th><th>Result</th><th></th></tr></thead><tbody>
    ${rows.map((r) => {
      const [kind, tag] = diagnose(r, t);
      const status = r.passed ? '<span class="pill good">Goal met</span> ' : '';
      return `<tr class="${r.id === best.id ? 'best' : ''}">
        <td><input type="checkbox" data-cmp="${r.id}" ${checked.has(r.id) ? 'checked' : ''} aria-label="Compare run ${r.num}"></td>
        <td><span class="swatch" style="background:var(--${colorOf.get(r.id)})"></span>#${r.num}${r.id === best.id ? ' <b>best</b>' : ''}</td>
        <td class="model-desc">${esc(r.label)}</td>
        <td class="num">${r.params.toLocaleString()}</td>
        <td class="num">${r.diverged ? '–' : fmtScore(r.trainScore, t)}</td>
        <td class="num"><b>${r.diverged ? '–' : fmtScore(r.testScore, t)}</b></td>
        <td class="num">${r.diverged ? '–' : t === 'cls' ? (r.gap * 100).toFixed(1) + ' pts' : fmtLoss(r.testLoss)}</td>
        <td class="num">${r.epochs}</td>
        <td class="num">${(r.ms / 1000).toFixed(1)}s</td>
        <td>${status}<span class="pill ${kind}">${tag}</span></td>
        <td><div class="row-actions"><button class="btn small" data-load="${r.id}">Load</button><button class="btn small ghost" data-del="${r.id}" aria-label="Delete run ${r.num}">Delete</button></div></td>
      </tr>`;
    }).join('')}</tbody></table>`;
  renderInsights(runs, ranked, t);
  drawCompare(runs.filter((r) => checked.has(r.id)).map((r) => ({ r, color: colorOf.get(r.id) })));
}
function renderInsights(runs, ranked, t) {
  const best = ranked[0], items = [];
  const score = (r) => fmtScore(r.testScore, t);
  if (runs.length === 1) {
    items.push(['win', 'Baseline', `Run #${best.num} scored ${score(best)} on the test set. Train a second model with one change and the lab will compare them.`]);
  } else {
    items.push(['win', 'Winner', `Run #${best.num} wins with ${score(best)} on unseen test data, using ${best.params.toLocaleString()} parameters (${esc(best.label)}).`]);
    const tol = t === 'cls' ? 0.015 : 0.01;
    const lean = runs.filter((r) => r !== best && !r.diverged && best.testScore - r.testScore <= tol && r.params < best.params * 0.6).sort((a, b) => a.params - b.params)[0];
    if (lean) items.push(['', 'Efficient', `Run #${lean.num} is nearly as good (${score(lean)}) with ${(best.params / Math.max(1, lean.params)).toFixed(1)}× fewer parameters. Smaller models are faster and usually generalize more reliably.`]);
    const worst = ranked[ranked.length - 1];
    if (worst !== best) {
      const reason = diagnose(worst, t);
      items.push(['', 'Weakest', `Run #${worst.num} scored ${worst.diverged ? 'nothing usable' : score(worst)}. Diagnosis: ${reason[1].toLowerCase()}. ${diffNote(worst, best, t)}`]);
    }
    if (t === 'cls') {
      const over = runs.filter((r) => !r.diverged && r.gap > 0.07).sort((a, b) => b.gap - a.gap)[0];
      if (over && over !== worst) items.push(['', 'Overfit', `Run #${over.num} had the biggest train/test gap: ${(over.gap * 100).toFixed(1)} points. A big gap means it learned the noise in the training set.`]);
    }
    const fast = runs.filter((r) => !r.diverged).map((r) => ({ r, ms: r.ms })).sort((a, b) => a.ms - b.ms)[0];
    if (fast && fast.r !== best && best.ms > fast.ms * 3) items.push(['', 'Trade-off', `Run #${fast.r.num} trained ${(best.ms / Math.max(1, fast.ms)).toFixed(0)}× faster than the winner. In real projects, training cost matters too.`]);
  }
  $('insights').innerHTML = items.map(([cls, tag, msg]) => `<li class="${cls}"><span class="tag">${tag}</span><span>${msg}</span></li>`).join('');
}
function diffNote(a, b, t) {
  const parts = [];
  if (a.hidden !== b.hidden) parts.push(`${b.hidden} hidden layer${b.hidden === 1 ? '' : 's'} instead of ${a.hidden}`);
  else if (a.params !== b.params) parts.push(`${b.params} parameters instead of ${a.params}`);
  const la = a.label.split(' · '), lb = b.label.split(' · ');
  if (la[1] !== lb[1]) parts.push(`features ${lb[1]} instead of ${la[1]}`);
  if (la[2] !== lb[2]) parts.push(`${lb[2]} instead of ${la[2]}`);
  if ((la[3] || '') !== (lb[3] || '')) parts.push(lb[3] ? lb[3] : 'no L2');
  return parts.length ? `The winner used ${parts.join(', ')}.` : '';
}
function drawCompare(items) {
  const maxX = Math.max(1, ...items.map(({ r }) => (r.curve.length - 1) * r.stride));
  drawLines($('compareCanvas'), items.map(({ r, color }) => ({ data: r.curve.map((v) => (v == null ? Infinity : v)), color: C[color], stride: r.stride })), maxX, 'Check runs in the table to compare their test loss');
  $('compareLegend').innerHTML = items.map(({ r, color }) => `<span><i class="line" style="background:var(--${color})"></i>#${r.num}</span>`).join('');
}
function loadRun(id) {
  const r = S.runs.find((x) => x.id === id); if (!r) return;
  if (S.T?.running) stopTraining(false);
  try { S.cfg = parseCode(r.code, task()); } catch (e) { toast('That run could not be loaded: ' + e.message); return; }
  S.code = r.code; $('code').value = r.code; S.T = null;
  renderBlocks(); renderResults(); saveDraft();
  toast(`Loaded run #${r.num} into the builder. Change something and train again.`);
}


/* ---------- Events ---------- */
function renderAll() { renderLessons(); renderBrief(); renderBlocks(); renderResults(); renderRuns(); setButtons(); }

$('lessons').addEventListener('click', (e) => { const b = e.target.closest('[data-id]'); if (b && b.dataset.id !== S.lessonId) loadLesson(b.dataset.id); });
$('tabBlocks').onclick = () => setMode('blocks');
$('tabCode').onclick = () => setMode('code');
$('features').addEventListener('change', (e) => {
  const keys = [...$('features').querySelectorAll('input:checked')].map((i) => i.dataset.feat);
  if (!keys.length) { e.target.checked = true; toast('The model needs at least one input feature.'); return; }
  const t = task(); S.cfg.featureKeys = keys; S.cfg.featureFn = featureFnFromKeys(keys, t); S.cfg.featureSrc = featureSrc(keys, t);
  blocksChanged();
});
$('resetFeatures').onclick = () => { const t = task(), k = [FEATS[t][0].key, ...(t === 'cls' ? ['y'] : [])]; S.cfg.featureKeys = k; S.cfg.featureFn = featureFnFromKeys(k, t); S.cfg.featureSrc = featureSrc(k, t); blocksChanged(); };
$('layers').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  const H = S.cfg.hidden;
  if (b.dataset.inc != null) H[+b.dataset.inc].units = Math.min(64, H[+b.dataset.inc].units + (H[+b.dataset.inc].units >= 8 ? 2 : 1));
  else if (b.dataset.dec != null) H[+b.dataset.dec].units = Math.max(1, H[+b.dataset.dec].units - (H[+b.dataset.dec].units > 8 ? 2 : 1));
  else if (b.dataset.rm != null) H.splice(+b.dataset.rm, 1);
  else return;
  blocksChanged();
});
$('layers').addEventListener('change', (e) => { if (e.target.dataset.act != null) { S.cfg.hidden[+e.target.dataset.act].act = e.target.value; blocksChanged(); } });
$('addLayer').onclick = () => { const prev = S.cfg.hidden[S.cfg.hidden.length - 1]; S.cfg.hidden.push({ units: prev ? prev.units : 4, act: prev ? prev.act : 'tanh' }); blocksChanged(); };
$('optimizer').onchange = (e) => { S.cfg.optimizer = e.target.value; blocksChanged(); };
$('lr').onchange = (e) => { S.cfg.lr = +e.target.value; blocksChanged(); };
$('epochs').onchange = (e) => { S.cfg.epochs = Math.max(1, Math.min(5000, Math.round(+e.target.value) || 100)); blocksChanged(); };
$('batch').onchange = (e) => { S.cfg.batchSize = e.target.value === 'full' ? 'full' : +e.target.value; blocksChanged(); };
$('l2').onchange = (e) => { S.cfg.l2 = +e.target.value; blocksChanged(); };
$('code').addEventListener('input', () => { S.code = $('code').value; saveDraft(); });
$('code').addEventListener('keydown', (e) => {
  if (e.key === 'Tab' && !e.shiftKey) { e.preventDefault(); document.execCommand('insertText', false, '  '); }
  if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) { e.preventDefault(); if (S.T?.running) stopTraining(false); S.T = null; startTraining(); }
});
$('trainBtn').onclick = () => { if (S.T?.running) pauseTraining(); else startTraining(); };
$('stopBtn').onclick = () => stopTraining(true);
$('showTest').onchange = drawBoundary;
$('sortRuns').onchange = renderRuns;
$('tableWrap').addEventListener('click', (e) => {
  const b = e.target.closest('button'); if (!b) return;
  if (b.dataset.load) loadRun(b.dataset.load);
  if (b.dataset.del) { S.runs = S.runs.filter((r) => r.id !== b.dataset.del); checked.delete(b.dataset.del); store.set('ailab.runs.v1', S.runs); renderRuns(); }
});
$('tableWrap').addEventListener('change', (e) => { const id = e.target.dataset.cmp; if (!id) return; e.target.checked ? checked.add(id) : checked.delete(id); renderRuns(); });
let clearArmed = 0;
$('clearRuns').onclick = () => {
  const b = $('clearRuns');
  if (!clearArmed) { b.textContent = 'Click again to clear'; clearArmed = setTimeout(() => { clearArmed = 0; b.textContent = 'Clear runs'; }, 3000); return; }
  clearTimeout(clearArmed); clearArmed = 0; b.textContent = 'Clear runs';
  const ids = new Set(lessonRuns().map((r) => r.id));
  S.runs = S.runs.filter((r) => !ids.has(r.id)); store.set('ailab.runs.v1', S.runs); S.lastRun = null; renderRuns(); renderDiagnosis();
};

/* Any edit to the builder invalidates a paused run, so the next Train starts fresh. */
document.querySelector('#lessonsView .builder').addEventListener('change', (e) => { if (S.T?.paused && e.target.id !== 'speed') { S.T = null; setButtons(); renderResults(); } });


function lessonsRedraw() { drawBoundary(); drawLoss(); drawNet(); renderRuns(); }
function initLessons() {
  const startId = store.get('ailab.lesson.v1', 'line');
  loadLesson(LESSONS.some((l) => l.id === startId) ? startId : 'line');
}
