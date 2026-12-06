/* RL Black Box: configure an experiment grid (algorithm × training-data schedule × seed), run it off the main thread,
   and rank every arm by how well it generalizes to unseen and harder levels. Core logic lives in rl.js. */
const RB = {
  cfg: store.get('ailab.rl.cfg.v1', null),
  exp: store.get('ailab.rl.exp.v1', null), // { cfg, runs } of the last experiment
  live: null, worker: null, stopMain: false, split: 'unseen', data: null, started: false,
};
const RB_DASH = { uniform: [], curriculum: [7, 4], adaptive: [2, 3] };
const RB_MARK = { uniform: 'circle', curriculum: 'square', adaptive: 'triangle' };
const RB_HUE = { ac: 'a1', a2c: 'a2', da2c: 'a3' };
const rbColor = (algo) => getComputedStyle(document.documentElement).getPropertyValue('--' + RB_HUE[algo]).trim();
const rbPts = (v) => (v >= 0 ? '+' : '−') + Math.abs(v * 100).toFixed(1) + ' pts';
const rbDefaults = (env) => ({ env, algos: ['ac', 'a2c', 'da2c'], schedules: ['uniform', 'curriculum'], seeds: 3, steps: RL.DEFAULTS[env].steps, nTrain: RL.DEFAULTS[env].nTrain, lr: RL.DEFAULTS[env].lr });
function rbSave() { store.set('ailab.rl.cfg.v1', RB.cfg); }
function rbSaveExp() { store.set('ailab.rl.exp.v1', RB.exp); }

/* ---------- Setup ---------- */
function initRLBox() {
  if (RB.started) return;
  RB.started = true;
  RB.cfg ||= rbDefaults('cartpole');
  rbRenderSetup();
  $('rbRun').onclick = rbStart;
  $('rbStop').onclick = rbStop;
  $('rbJson').onclick = () => rbDownload('json');
  $('rbCsv').onclick = () => rbDownload('csv');
  $('rbClear').onclick = () => { if (RB.live) return; RB.exp = null; rbSaveExp(); rbRenderAll(); };
  $('rbSplit').onchange = (e) => { RB.split = e.target.value; rbDrawCurves(); };
  for (const id of ['rbCurves', 'rbDiff']) rbHover($(id));
  if (RB.exp) RB.data = RL.makeData(RB.exp.cfg);
}
function rbRenderSetup() {
  const c = RB.cfg, E = RL.ENVS[c.env], lock = !!RB.live;
  const opt = (vals, cur, fmt = String) => vals.map((v) => `<option value="${v}" ${v === cur ? 'selected' : ''}>${fmt(v)}</option>`).join('');
  const check = (group, key, item, on) => `<label class="rb-check"><input type="checkbox" data-${group}="${key}" ${on ? 'checked' : ''} ${lock ? 'disabled' : ''}>
    <span><b>${item.name}</b>${group === 'algo' ? `<svg width="22" height="10" aria-hidden="true"><line x1="1" y1="5" x2="21" y2="5" stroke="var(--${RB_HUE[key]})" stroke-width="3" stroke-linecap="round"/></svg>` : `<svg width="26" height="10" aria-hidden="true"><line x1="1" y1="5" x2="25" y2="5" stroke="var(--muted)" stroke-width="2" stroke-dasharray="${RB_DASH[key].join(' ')}"/></svg>`}<small>${item.blurb}</small></span></label>`;
  const nRuns = c.algos.length * c.schedules.length * c.seeds;
  $('rbSetup').innerHTML = `
    <div class="group"><div class="label">Environment</div>
      <div class="hp-grid rb-env"><label class="field"><span>Task family</span><select id="rbEnv" ${lock ? 'disabled' : ''}>${opt(Object.keys(RL.ENVS), c.env, (k) => RL.ENVS[k].name)}</select></label></div>
      <p class="hint" style="margin:0">${E.blurb}</p></div>
    <div class="group"><div class="label">Algorithms</div>${Object.entries(RL.ALGOS).map(([k, a]) => check('algo', k, a, c.algos.includes(k))).join('')}</div>
    <div class="group"><div class="label">Training data</div>${Object.entries(RL.SCHEDULES).map(([k, s]) => check('sched', k, s, c.schedules.includes(k))).join('')}</div>
    <div class="group"><div class="label">Budget (identical for every arm)</div>
      <div class="hp-grid">
        <label class="field"><span>Steps per run</span><select id="rbSteps" ${lock ? 'disabled' : ''}>${opt([20000, 40000, 60000, 120000, 200000, 400000], c.steps, (v) => (v / 1000) + 'k')}</select></label>
        <label class="field"><span>Training levels</span><select id="rbTrain" ${lock ? 'disabled' : ''}>${opt([8, 16, 32, 64, 128, 256], c.nTrain)}</select></label>
        <label class="field"><span>Seeds per arm</span><select id="rbSeeds" ${lock ? 'disabled' : ''}>${opt([1, 2, 3, 4, 5, 8], c.seeds)}</select></label>
        <label class="field"><span>Learning rate</span><select id="rbLr" ${lock ? 'disabled' : ''}>${opt([0.0003, 0.0007, 0.001, 0.002, 0.003], c.lr)}</select></label>
      </div></div>`;
  $('rbCount').textContent = nRuns ? `${nRuns} runs: ${c.algos.length} algorithm${c.algos.length === 1 ? '' : 's'} × ${c.schedules.length} schedule${c.schedules.length === 1 ? '' : 's'} × ${c.seeds} seed${c.seeds === 1 ? '' : 's'}` : 'Pick at least one algorithm and one schedule.';
  $('rbRun').disabled = !nRuns || lock;
  $('rbStop').disabled = !lock;
  $('rbEnv').onchange = (e) => { RB.cfg = { ...rbDefaults(e.target.value), algos: c.algos, schedules: c.schedules, seeds: c.seeds }; rbSave(); rbRenderSetup(); };
  const num = (id, key) => ($(id).onchange = (e) => { c[key] = Number(e.target.value); rbSave(); rbRenderSetup(); });
  num('rbSteps', 'steps'); num('rbTrain', 'nTrain'); num('rbSeeds', 'seeds'); num('rbLr', 'lr');
  $('rbSetup').querySelectorAll('input[data-algo], input[data-sched]').forEach((el) => (el.onchange = () => {
    const pick = (attr, keys) => keys.filter((k) => $('rbSetup').querySelector(`input[data-${attr}="${k}"]`).checked);
    c.algos = pick('algo', Object.keys(RL.ALGOS)); c.schedules = pick('sched', Object.keys(RL.SCHEDULES));
    rbSave(); rbRenderSetup();
  }));
}

/* ---------- Running ---------- */
function rbStart() {
  const cfg = RL.config({ ...RB.cfg });
  RB.exp = { cfg, runs: [] };
  RB.data = RL.makeData(cfg);
  RB.live = { total: cfg.algos.length * cfg.schedules.length * cfg.seeds, index: 0, spec: null, pts: [], t0: performance.now(), mode: 'worker' };
  RB.stopMain = false;
  rbRenderSetup(); rbRenderAll();
  let heard = false;
  try {
    const w = new Worker(URL.createObjectURL(new Blob([RL.workerSource()], { type: 'text/javascript' })));
    w.onmessage = (m) => { heard = true; rbEvent(m.data); };
    w.onerror = (e) => { e.preventDefault(); w.terminate(); RB.worker = null; if (!heard && RB.live) rbRunMain(cfg); else if (RB.live) { toast('The experiment crashed: ' + e.message); rbFinish(); } };
    w.postMessage(cfg);
    RB.worker = w;
  } catch { rbRunMain(cfg); }
}
// Fallback when Workers are blocked: time-slice the generator on the main thread.
function rbRunMain(cfg) {
  RB.live.mode = 'main';
  const it = RL.runExperiment(cfg, rbEvent);
  const tick = () => {
    if (RB.stopMain) return;
    const end = performance.now() + 14;
    while (performance.now() < end) if (it.next().done) { rbEvent({ type: 'finished' }); return; }
    setTimeout(tick, 0);
  };
  tick();
}
let rbQueued = false;
function rbEvent(e) {
  const L = RB.live;
  if (!L) return;
  if (e.type === 'run') { L.index = e.index; L.spec = e.spec; L.pts = []; L.runT0 = performance.now(); }
  else if (e.type === 'curve') L.pts.push(e.point);
  else if (e.type === 'done') { RB.exp.runs.push(e.result); rbSaveExp(); rbRenderBoard(); }
  else if (e.type === 'finished') { rbFinish(); toast('Experiment finished'); return; }
  if (!rbQueued) { rbQueued = true; requestAnimationFrame(() => { rbQueued = false; rbRenderTiles(); rbDrawCurves(); rbDrawDiff(); }); }
}
function rbStop() {
  if (!RB.live) return;
  RB.worker?.terminate(); RB.worker = null; RB.stopMain = true;
  toast(`Stopped. ${RB.exp.runs.length} finished run${RB.exp.runs.length === 1 ? '' : 's'} kept.`);
  rbFinish();
}
function rbFinish() { RB.worker?.terminate(); RB.worker = null; RB.live = null; rbSaveExp(); rbRenderSetup(); rbRenderAll(); }

/* ---------- Results ---------- */
function rbSummary() { return RB.exp?.runs.length ? RL.summarize(RB.exp.runs, RB.exp.cfg) : null; }
function rbRenderAll() { rbRenderTiles(); rbDrawCurves(); rbDrawDiff(); rbRenderBoard(); }
function rbRedraw() { if (!RB.started) return; rbDrawCurves(); rbDrawDiff(); }

function rbRenderTiles() {
  const L = RB.live, S = rbSummary(), best = S?.rows[0];
  let progress = '–', sub = '';
  if (L) {
    const frac = (L.index + (L.pts.length ? L.pts[L.pts.length - 1].t / RB.exp.cfg.steps : 0)) / L.total;
    const el = (performance.now() - L.t0) / 1000, eta = frac > 0.02 ? (el / frac) * (1 - frac) : NaN;
    progress = `${RB.exp.runs.length} / ${L.total}`;
    sub = `${L.spec ? `${RL.armName(L.spec)}, seed ${L.spec.seed}` : 'Starting…'}${isFinite(eta) ? ` · about ${eta < 90 ? Math.ceil(eta) + ' s' : Math.ceil(eta / 60) + ' min'} left` : ''}`;
    $('rbBar').style.width = (frac * 100).toFixed(1) + '%';
  } else if (RB.exp) { progress = `${RB.exp.runs.length} runs`; sub = 'Last experiment'; $('rbBar').style.width = RB.exp.runs.length ? '100%' : '0%'; }
  else $('rbBar').style.width = '0%';
  $('rbStatus').textContent = sub || 'Nothing has run yet.';
  $('rbTiles').innerHTML = [
    ['Runs done', progress],
    ['Leader', best ? esc(best.name) : '–'],
    ['Generalization', best ? pct(best.gen.mean) : '–'],
  ].map(([k, v]) => `<div class="tile"><span class="label">${k}</span><b>${v}</b></div>`).join('');
}

function rbArms() {
  const cfg = RB.exp?.cfg;
  if (!cfg) return [];
  const arms = [];
  for (const algo of cfg.algos) for (const schedule of cfg.schedules) arms.push({ algo, schedule, key: `${algo}|${schedule}`, name: RL.armName({ algo, schedule }) });
  return arms;
}
function rbLegend() {
  $('rbLegend').innerHTML = rbArms().map((a) => `<span><svg width="24" height="10" aria-hidden="true"><line x1="1" y1="5" x2="23" y2="5" stroke="var(--${RB_HUE[a.algo]})" stroke-width="2.5" stroke-dasharray="${RB_DASH[a.schedule].join(' ')}"/></svg> ${esc(a.name)}</span>`).join('');
}

function rbDrawCurves() {
  const cfg = RB.exp?.cfg, key = RB.split, series = [];
  rbLegend();
  if (cfg) {
    for (const a of rbArms()) {
      const runs = RB.exp.runs.filter((r) => r.arm === a.key);
      if (!runs.length) continue;
      const n = Math.min(...runs.map((r) => r.curve.length));
      const pts = Array.from({ length: n }, (_, i) => [runs[0].curve[i].t, rbMean(runs.map((r) => r.curve[i][key]))]);
      series.push({ name: `${a.name} (${runs.length} seed${runs.length === 1 ? '' : 's'})`, algo: a.algo, schedule: a.schedule, pts });
    }
    const L = RB.live;
    if (L?.spec && L.pts.length) series.push({ name: `${RL.armName(L.spec)}, seed ${L.spec.seed} (running)`, algo: L.spec.algo, schedule: L.spec.schedule, pts: L.pts.map((p) => [p.t, p[key]]), faint: true });
  }
  rbChart($('rbCurves'), {
    series, xMax: cfg?.steps || 1, xFmt: (v) => (v >= 1000 ? Math.round(v / 1000) + 'k' : String(Math.round(v))),
    empty: cfg ? 'The first curve appears a few seconds into the run' : 'Run an experiment to see learning curves', xLabel: 'environment steps',
  });
}

function rbDrawDiff() {
  const cfg = RB.exp?.cfg, bins = 10, series = [];
  if (cfg) {
    for (const a of rbArms()) {
      const lv = RB.exp.runs.filter((r) => r.arm === a.key).flatMap((r) => r.levels.filter((l) => l.split !== 'seen'));
      if (!lv.length) continue;
      const pts = [];
      for (let b = 0; b < bins; b++) {
        const inBin = lv.filter((l) => Math.min(bins - 1, Math.floor(l.d * bins)) === b);
        if (inBin.length) pts.push([(b + 0.5) / bins, rbMean(inBin.map((l) => l.score))]);
      }
      series.push({ name: a.name, algo: a.algo, schedule: a.schedule, pts, markers: true });
    }
  }
  rbChart($('rbDiff'), {
    series, xMax: 1, xFmt: (v) => v.toFixed(1), band: cfg ? cfg.trainMax : null,
    rug: RB.data ? RB.data.train.map((l) => l.d) : null, xLabel: 'level difficulty',
    empty: cfg ? 'Fills in when the first run finishes' : 'Run an experiment to see where each arm breaks down',
  });
}

/* Line chart on a 0–100% y-axis with crosshair hover. */
function rbChart(cv, o) {
  const { ctx, w, h } = fitCanvas(cv), pad = { l: 40, r: 12, t: 10, b: 34 };
  ctx.clearRect(0, 0, w, h);
  ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
  const X = (v) => pad.l + (v / o.xMax) * (w - pad.l - pad.r), Y = (v) => pad.t + (1 - v) * (h - pad.t - pad.b);
  cv._rb = { o, X, Y, pad, w, h };
  if (o.band != null) {
    ctx.globalAlpha = 0.6; ctx.fillStyle = C.sunk; ctx.fillRect(X(0), pad.t, X(o.band) - X(0), h - pad.t - pad.b); ctx.globalAlpha = 1;
    ctx.fillStyle = C.muted; ctx.textAlign = 'left'; ctx.textBaseline = 'top'; ctx.fillText('trained on', X(0) + 6, pad.t + 4);
    ctx.textAlign = 'right'; ctx.fillText('never seen →', w - pad.r - 4, pad.t + 4);
  }
  ctx.strokeStyle = C.line; ctx.lineWidth = 1; ctx.fillStyle = C.muted; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  for (let v = 0; v <= 1.0001; v += 0.25) { const y = Math.round(Y(v)) + 0.5; ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke(); ctx.fillText(Math.round(v * 100) + '%', pad.l - 6, y); }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  for (let i = 0; i <= 4; i++) { const v = (o.xMax * i) / 4; ctx.fillText(o.xFmt(v), X(v), h - pad.b + 5); }
  ctx.fillText(o.xLabel, (pad.l + w - pad.r) / 2, h - 14);
  if (o.rug) { ctx.strokeStyle = C.muted; for (const d of o.rug) { const x = Math.round(X(d)) + 0.5; ctx.beginPath(); ctx.moveTo(x, h - pad.b - 5); ctx.lineTo(x, h - pad.b); ctx.stroke(); } }
  if (!o.series.length) { ctx.fillStyle = C.muted; ctx.textBaseline = 'middle'; ctx.fillText(o.empty, (pad.l + w - pad.r) / 2, (pad.t + h - pad.b) / 2); return; }
  for (const s of o.series) {
    const col = rbColor(s.algo);
    ctx.globalAlpha = s.faint ? 0.55 : 1;
    ctx.strokeStyle = col; ctx.lineWidth = s.faint ? 1.5 : 2; ctx.setLineDash(RB_DASH[s.schedule]); ctx.lineJoin = 'round';
    ctx.beginPath(); s.pts.forEach(([x, y], i) => (i ? ctx.lineTo(X(x), Y(y)) : ctx.moveTo(X(x), Y(y)))); ctx.stroke(); ctx.setLineDash([]);
    if (s.markers) for (const [x, y] of s.pts) rbMarker(ctx, RB_MARK[s.schedule], X(x), Y(y), col);
    ctx.globalAlpha = 1;
  }
  if (cv._hx != null) {
    const x = cv._hx;
    ctx.strokeStyle = C.muted; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(Math.round(X(x)) + 0.5, pad.t); ctx.lineTo(Math.round(X(x)) + 0.5, h - pad.b); ctx.stroke();
  }
}
function rbMarker(ctx, shape, x, y, col) {
  ctx.fillStyle = col; ctx.strokeStyle = C.surface; ctx.lineWidth = 2; ctx.beginPath();
  if (shape === 'square') ctx.rect(x - 4, y - 4, 8, 8);
  else if (shape === 'triangle') { ctx.moveTo(x, y - 5); ctx.lineTo(x + 5, y + 4); ctx.lineTo(x - 5, y + 4); ctx.closePath(); }
  else ctx.arc(x, y, 4.5, 0, Math.PI * 2);
  ctx.fill(); ctx.stroke();
}
function rbHover(cv) {
  const tip = cv.parentElement.querySelector('.rb-tip');
  const hide = () => { tip.hidden = true; cv._hx = null; rbRedraw(); };
  cv.addEventListener('pointerleave', hide);
  cv.addEventListener('pointermove', (ev) => {
    const g = cv._rb;
    if (!g || !g.o.series.length) return;
    const rect = cv.getBoundingClientRect(), mx = ev.clientX - rect.left;
    const xs = [...new Set(g.o.series.flatMap((s) => s.pts.map((p) => p[0])))];
    if (!xs.length) return;
    const near = xs.reduce((b, x) => (Math.abs(g.X(x) - mx) < Math.abs(g.X(b) - mx) ? x : b), xs[0]);
    cv._hx = near; rbRedraw();
    const rows = g.o.series.map((s) => ({ s, p: s.pts.find((p) => p[0] === near) })).filter((r) => r.p).sort((a, b) => b.p[1] - a.p[1]);
    tip.innerHTML = `<div class="rb-tip-h">${g.o.xLabel === 'level difficulty' ? `Difficulty ${(near - 0.05).toFixed(1)}–${(near + 0.05).toFixed(1)}${g.o.band != null && near > g.o.band ? ' (never trained on)' : ''}` : `${Math.round(near).toLocaleString()} steps`}</div>` +
      rows.map(({ s, p }) => `<div class="rb-tip-r"><svg width="18" height="8" aria-hidden="true"><line x1="1" y1="4" x2="17" y2="4" stroke="var(--${RB_HUE[s.algo]})" stroke-width="2.5" stroke-dasharray="${RB_DASH[s.schedule].join(' ')}"/></svg><span>${esc(s.name)}</span><b>${pct(p[1])}</b></div>`).join('');
    tip.hidden = false;
    const tw = tip.offsetWidth, left = g.X(near) + 14 + tw > rect.width ? g.X(near) - 14 - tw : g.X(near) + 14;
    tip.style.left = Math.max(0, left) + 'px'; tip.style.top = '8px';
  });
}

function rbRenderBoard() {
  const S = rbSummary(), cfg = RB.exp?.cfg;
  $('rbJson').disabled = $('rbCsv').disabled = !S;
  $('rbClear').disabled = !RB.exp || !!RB.live;
  $('rbBoardSub').textContent = cfg ? `${RL.ENVS[cfg.env].name} · ${cfg.steps.toLocaleString()} steps per run · ${cfg.nTrain} training levels with difficulty up to ${cfg.trainMax} · scored on ${cfg.nEval} levels per test set` : 'Ranked by generalization: the average score on unseen levels and on harder levels.';
  if (!S) {
    $('rbTable').innerHTML = '<div class="empty">No results yet. Pick algorithms and training-data schedules, then press Run experiment.</div>';
    $('rbInsights').innerHTML = '<li><span class="tag">How it works</span><span>Every arm gets the same network, learning rate, step budget and training levels. Each is then scored on three sealed test sets: levels it trained on, new levels of the same difficulty, and harder levels outside its training range.</span></li>';
    return;
  }
  // 95% intervals from 2 seeds use t = 12.7 and swamp the table, so they appear from 3 seeds on.
  const ci = (s) => (s.n >= 3 && isFinite(s.ci) ? ` <span class="rb-ci" title="95% confidence interval across seeds">±${(s.ci * 100).toFixed(1)}</span>` : '');
  $('rbTable').innerHTML = `<table><thead><tr><th>Rank</th><th>Arm</th><th class="num">Seen levels</th><th class="num">Unseen levels</th><th class="num">Harder levels</th><th class="num">Overfit gap</th><th class="num">Generalization</th><th class="num">Seeds</th></tr></thead><tbody>
    ${S.rows.map((r, i) => `<tr class="${i === 0 && S.rows.length > 1 ? 'best' : ''}">
      <td>${i + 1}</td>
      <td><svg width="24" height="10" aria-hidden="true" style="margin-right:6px"><line x1="1" y1="5" x2="23" y2="5" stroke="var(--${RB_HUE[r.algo]})" stroke-width="2.5" stroke-dasharray="${RB_DASH[r.schedule].join(' ')}"/></svg>${esc(r.name)}</td>
      <td class="num">${pct(r.seen.mean)}</td><td class="num">${pct(r.unseen.mean)}${ci(r.unseen)}</td><td class="num">${pct(r.harder.mean)}${ci(r.harder)}</td>
      <td class="num">${(r.gap.mean * 100).toFixed(1)} pts</td><td class="num"><b>${pct(r.gen.mean)}</b>${ci(r.gen)}</td><td class="num">${r.runs.length}</td></tr>`).join('')}
    </tbody></table>`;
  const items = [], best = S.rows[0], v = S.verdict;
  if (v?.runnerUp) {
    const call = v.sig === null ? 'Run 2 or more seeds per arm to check whether this lead is real.' : v.sig ? `It beats ${esc(v.runnerUp)} by more than seed-to-seed noise (Welch t-test, 95%).` : `Its lead over ${esc(v.runnerUp)} is within seed-to-seed noise, so treat them as tied. More seeds would separate them.`;
    items.push(['win', 'Winner', `${esc(best.name)} generalizes best: ${pct(best.gen.mean)} averaged over unseen and harder levels. ${call}`]);
  } else items.push(['win', 'Result', `${esc(best.name)} scores ${pct(best.gen.mean)} averaged over unseen and harder levels.`]);
  const tagOf = (l) => (l.startsWith('Diverse training') ? 'Head-to-head' : l.startsWith('Diversity') ? 'Diversity' : l.startsWith('Batched') ? 'A2C vs AC' : 'Curriculum');
  for (const e of S.effects) items.push([e.sig && e.delta > 0 ? 'win' : '', tagOf(e.label), `${esc(e.label)}: ${rbPts(e.delta)} generalization, averaged across the other factor. ${e.sig === null ? 'Needs 2+ seeds to test.' : e.sig ? 'Larger than seed noise.' : 'Within seed noise.'}`]);
  const over = [...S.rows].sort((a, b) => b.gap.mean - a.gap.mean)[0];
  if (over.gap.mean > 0.08) items.push(['', 'Overfit', `${esc(over.name)} scores ${pct(over.seen.mean)} on its training levels but ${pct(over.unseen.mean)} on new ones of the same difficulty, so it memorized levels instead of learning the skill. More training levels usually shrink this gap.`]);
  const ext = [...S.rows].sort((a, b) => b.harder.mean - a.harder.mean)[0];
  if (ext !== best) items.push(['', 'Extrapolation', `${esc(ext.name)} holds up best on harder levels (${pct(ext.harder.mean)}), even though it is not the overall leader.`]);
  if (cfg.seeds < 3) items.push(['', 'Tip', 'With fewer than 3 seeds per arm the confidence intervals are very wide. Use 3–5 seeds before deciding which method wins.']);
  $('rbInsights').innerHTML = items.map(([cls, tag, msg]) => `<li class="${cls}"><span class="tag">${tag}</span><span>${msg}</span></li>`).join('');
}

/* ---------- Flight recorder export ---------- */
function rbDownload(kind) {
  const S = rbSummary();
  if (!S) return;
  let body, type;
  if (kind === 'json') {
    body = JSON.stringify({ exportedAt: new Date().toISOString(), cfg: RB.exp.cfg, summary: { ...S, rows: S.rows.map(({ runs, ...r }) => r) }, runs: RB.exp.runs }, null, 1);
    type = 'application/json';
  } else {
    const cols = ['arm', 'algo', 'schedule', 'seed', 'seen', 'unseen', 'harder', 'gap', 'gen', 'episodes', 'secs'];
    body = [cols.join(','), ...RB.exp.runs.map((r) => cols.map((c) => (c === 'arm' ? `"${RL.armName(r)}"` : typeof r[c] === 'number' ? +r[c].toFixed(4) : r[c])).join(','))].join('\n');
    type = 'text/csv';
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([body], { type }));
  a.download = `rl-blackbox-${RB.exp.cfg.env}-${new Date().toISOString().slice(0, 10)}.${kind}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
const rbMean = (a) => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
