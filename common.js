/* Shared helpers used by Lessons and Data Lab. */
/* ---------- Storage ---------- */
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} },
};


const $ = (id) => document.getElementById(id);

const pct = (v) => (v * 100).toFixed(1) + '%';

const fmtLoss = (v) => (v == null || !isFinite(v) ? '–' : v < 0.001 ? v.toExponential(1) : v.toFixed(4));
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

/* ---------- Colors ---------- */
let C = {};
function readColors() {
  const cs = getComputedStyle(document.documentElement);
  for (const k of ['bg', 'surface', 'sunk', 'ink', 'muted', 'line', 'accent', 'c0', 'c1', 's1', 's2', 's3', 's4', 's5', 's6']) C[k] = cs.getPropertyValue('--' + k).trim();
}
const hexRgb = (h) => { const n = parseInt(h.replace('#', ''), 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255]; };
const SERIES = ['s1', 's2', 's3', 's4', 's5', 's6'];

function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext('2d'); ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}


/* ---------- Drawing: line charts ---------- */
function drawLines(cv, series, maxX, emptyMsg) {
  const { ctx, w, h } = fitCanvas(cv);
  ctx.clearRect(0, 0, w, h);
  const pad = { l: 46, r: 12, t: 8, b: 22 };
  const vals = series.flatMap((s) => s.data).filter((v) => isFinite(v) && v > 0);
  ctx.font = '11px ' + getComputedStyle(document.body).fontFamily;
  if (!vals.length) {
    ctx.fillStyle = C.muted; ctx.textAlign = 'center'; ctx.fillText(emptyMsg, w / 2, h / 2); return;
  }
  let lo = Math.floor(Math.log10(Math.min(...vals))), hi = Math.ceil(Math.log10(Math.max(...vals)));
  if (hi - lo < 1) hi = lo + 1;
  const X = (i) => pad.l + (i / Math.max(1, maxX)) * (w - pad.l - pad.r);
  const Y = (v) => pad.t + (1 - (Math.log10(Math.max(v, 10 ** lo)) - lo) / (hi - lo)) * (h - pad.t - pad.b);
  ctx.strokeStyle = C.line; ctx.fillStyle = C.muted; ctx.lineWidth = 1; ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
  const stepD = Math.max(1, Math.ceil((hi - lo) / 4));
  for (let d = lo; d <= hi; d += stepD) {
    const y = Y(10 ** d);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(d >= 0 ? String(10 ** d) : (10 ** d).toFixed(-d), pad.l - 6, y);
  }
  ctx.textAlign = 'center'; ctx.textBaseline = 'top';
  const nice = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 5000];
  const tick = nice.find((n) => maxX / n <= 5) || 5000;
  for (let e = 0; e <= maxX; e += tick) ctx.fillText(String(e), X(e), h - pad.b + 6);
  for (const s of series) {
    if (!s.data.length) continue;
    ctx.beginPath(); ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash ? [5, 4] : []);
    const stride = s.stride || 1;
    s.data.forEach((v, i) => { const x = X(i * stride), y = Y(isFinite(v) ? v : 10 ** hi); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
    ctx.stroke(); ctx.setLineDash([]);
    const lv = s.data[s.data.length - 1];
    if (isFinite(lv)) { ctx.beginPath(); ctx.arc(X((s.data.length - 1) * stride), Y(lv), 3, 0, Math.PI * 2); ctx.fillStyle = s.color; ctx.fill(); }
  }
}

function diagnose(r, t) {
  if (r.diverged) return ['bad', 'Diverged', 'The loss blew up to infinity. The learning rate is too high for this model, so each step overshoots. Try a smaller learning rate.'];
  if (t !== 'reg') {
    if (r.trainScore < 0.8) return ['warn', 'Underfitting', `Only ${pct(r.trainScore)} correct even on the training data. The model cannot represent this shape yet. Add neurons, layers, or better features, or train longer.`];
    if (r.gap > 0.07) return ['warn', 'Overfitting', `${pct(r.trainScore)} on training points but ${pct(r.testScore)} on new ones. It memorized the training set. Try a higher L2 penalty, a smaller network, or fewer epochs.`];
  } else {
    if (r.trainScore < 0.8) return ['warn', 'Underfitting', `Training R² is only ${r.trainScore.toFixed(2)}. The curve is too simple to follow the data. Add a hidden layer or polynomial features.`];
    if (r.testLoss > r.trainLoss * 2 && r.testLoss - r.trainLoss > 0.005) return ['warn', 'Overfitting', `Test error is ${(r.testLoss / r.trainLoss).toFixed(1)}× the training error. The curve is chasing noise. Add L2 or shrink the network.`];
  }
  if (r.bestEpoch < r.epochs * 0.6 && r.testLoss > r.minTestLoss * 1.3) return ['warn', 'Stopped too late', `Test loss was lowest at epoch ${r.bestEpoch} and then climbed. That is the start of overfitting. Fewer epochs or more L2 would help.`];
  return ['good', 'Generalizes well', t !== 'reg' ? `${pct(r.testScore)} correct on test points it never saw during training.` : `Test R² of ${r.testScore.toFixed(3)} on points it never saw during training.`];
}

/* ---------- Toast ---------- */
let toastTimer;
function toast(msg) { const t = $('toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => (t.hidden = true), 3200); }

