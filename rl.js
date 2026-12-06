/* RL Black Box core: procedurally generated environments, actor-critic agents, training-data schedules,
   and a sealed experiment runner that scores every arm on the same seen / unseen / harder levels.
   No DOM and no dependencies, so it runs in the browser, in a Web Worker and in Node (see rl-cli.js). */
function RLFactory() {
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  const mix = (...xs) => xs.reduce((h, x) => Math.imul(h ^ (x >>> 0), 0x9E3779B1) ^ (h >>> 13), 0x811C9DC5) >>> 0;
  const lerp = (a, b, t) => a + (b - a) * t;
  const mean = (a) => (a.length ? a.reduce((s, v) => s + v, 0) / a.length : NaN);
  const sd = (a) => { if (a.length < 2) return 0; const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };

  /* ---------- Environments ----------
     A level is one piece of training data: a seed plus a difficulty d in [0, 1].
     create(level, r) returns { reset() -> obs, step(a) -> { obs, r, term, trunc }, score() -> 0..1 }. */
  const ENVS = {
    cartpole: {
      name: 'Cart-pole family',
      blurb: 'Balance a pole on a cart. Every level has its own pole length, motor strength, cart mass, random shoves and sensor noise. Higher difficulty means a shorter pole, a weaker motor, more shoves and noisier sensors.',
      obsDim: 4, nAct: 2, maxSteps: 300, scoreName: 'time balanced',
      level(seed, d) {
        const r = rng(seed), j = () => 1 + (r() * 2 - 1) * 0.08;
        return { seed, d, len: lerp(0.9, 0.06, d) * j(), force: lerp(12, 4, d) * j(), massCart: lerp(0.8, 2.5, d) * j(), push: lerp(0, 0.1, d), noise: lerp(0, 0.5, d) * j() };
      },
      create(lv, r) {
        const g = 9.8, mp = 0.1, mc = lv.massCart, total = mp + mc, l = lv.len, pml = mp * l, tau = 0.02, max = this.maxSteps;
        let x, xd, th, thd, t;
        const n = () => (r() + r() + r() - 1.5) * 2 * lv.noise;
        const obs = () => [x / 2.4 + n(), xd / 3 + n(), th / 0.21 + n(), thd / 3 + n()];
        return {
          reset() { x = (r() - 0.5) * 0.1; xd = (r() - 0.5) * 0.1; th = (r() - 0.5) * 0.1; thd = (r() - 0.5) * 0.1; t = 0; return obs(); },
          step(a) {
            let f = a ? lv.force : -lv.force;
            if (r() < lv.push) f += (r() < 0.5 ? -3 : 3) * lv.force;
            const c = Math.cos(th), s = Math.sin(th);
            const tmp = (f + pml * thd * thd * s) / total;
            const tha = (g * s - c * tmp) / (l * (4 / 3 - (mp * c * c) / total));
            const xa = tmp - (pml * tha * c) / total;
            x += tau * xd; xd += tau * xa; th += tau * thd; thd += tau * tha; t++;
            const term = Math.abs(x) > 2.4 || Math.abs(th) > 0.21;
            return { obs: obs(), r: 0.1, term, trunc: !term && t >= max };
          },
          score: () => t / max,
        };
      },
    },
    maze: {
      name: 'Procedural mazes',
      blurb: 'Reach the goal in a randomly generated grid. The agent sees a 5×5 window around itself and the direction to the goal. Higher difficulty means bigger grids and more walls.',
      obsDim: 26, nAct: 4, scoreName: 'goals reached',
      level(seed, d) {
        const r = rng(seed), size = 7 + 2 * Math.round(d * 2), density = lerp(0.04, 0.34, d);
        for (let tries = 0; ; tries++) {
          const wall = new Uint8Array(size * size);
          for (let i = 0; i < wall.length; i++) wall[i] = r() < density ? 1 : 0;
          const free = [];
          for (let i = 0; i < wall.length; i++) if (!wall[i]) free.push(i);
          if (free.length < 2) continue;
          const start = free[(r() * free.length) | 0], goal = free[(r() * free.length) | 0];
          const dist = bfs(wall, size, start, goal);
          if (start !== goal && dist >= size / 2 || (tries > 60 && dist > 0)) return { seed, d, size, wall, start, goal, dist };
        }
      },
      create(lv, r) {
        const { size, wall, goal } = lv, max = 4 * size, gx = goal % size, gy = (goal / size) | 0;
        let pos, t, reached;
        const blocked = (x, y) => x < 0 || y < 0 || x >= size || y >= size || wall[y * size + x] === 1;
        const obs = () => {
          const x = pos % size, y = (pos / size) | 0, o = [];
          for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) if (dx || dy) o.push(blocked(x + dx, y + dy) ? 1 : 0);
          o.push((gx - x) / size, (gy - y) / size);
          return o;
        };
        return {
          reset() { pos = lv.start; t = 0; reached = false; return obs(); },
          step(a) {
            const x = pos % size, y = (pos / size) | 0, nx = x + [0, 1, 0, -1][a], ny = y + [-1, 0, 1, 0][a];
            // Potential-based shaping toward the goal (keeps the optimal policy unchanged, Ng et al. 1999).
            const phi = (p) => -0.5 * (Math.abs(gx - (p % size)) + Math.abs(gy - ((p / size) | 0))) / size, before = phi(pos);
            if (!blocked(nx, ny)) pos = ny * size + nx;
            t++;
            reached = pos === goal;
            return { obs: obs(), r: (reached ? 1 : -0.01) + 0.99 * (reached ? 0 : phi(pos)) - before, term: reached, trunc: !reached && t >= max };
          },
          score: () => (reached ? 1 : 0),
        };
      },
    },
  };
  function bfs(wall, size, from, to) {
    const dist = new Int32Array(size * size).fill(-1), q = [from];
    dist[from] = 0;
    for (let qi = 0; qi < q.length; qi++) {
      const p = q[qi], x = p % size, y = (p / size) | 0;
      if (p === to) return dist[p];
      for (const [dx, dy] of [[0, 1], [1, 0], [0, -1], [-1, 0]]) {
        const nx = x + dx, ny = y + dy, n = ny * size + nx;
        if (nx >= 0 && ny >= 0 && nx < size && ny < size && !wall[n] && dist[n] < 0) { dist[n] = dist[p] + 1; q.push(n); }
      }
    }
    return -1;
  }

  /* ---------- Network: tanh trunk shared by K policy heads and one value head ---------- */
  function layer(nIn, nOut, gain, r) {
    const W = new Float64Array(nIn * nOut), a = gain * Math.sqrt(3 / nIn);
    for (let i = 0; i < W.length; i++) W[i] = (r() * 2 - 1) * a;
    const z = (n) => new Float64Array(n);
    return { nIn, nOut, W, b: z(nOut), gW: z(W.length), gb: z(nOut), mW: z(W.length), vW: z(W.length), mb: z(nOut), vb: z(nOut) };
  }
  function makeNet(nIn, hidden, nHeads, nAct, r) {
    const trunk = [];
    for (let i = 0, p = nIn; i < hidden.length; p = hidden[i++]) trunk.push(layer(p, hidden[i], 1.2, r));
    const top = hidden[hidden.length - 1], heads = [];
    for (let k = 0; k < nHeads; k++) heads.push(layer(top, nAct, 0.01, r));
    heads.push(layer(top, 1, 1, r));
    return { trunk, heads, nHeads, t: 0 };
  }
  function forward(net, x) {
    const hs = [x];
    let h = x;
    for (const L of net.trunk) {
      const o = new Float64Array(L.nOut);
      for (let j = 0; j < L.nOut; j++) {
        let s = L.b[j];
        for (let i = 0, off = j * L.nIn; i < L.nIn; i++) s += L.W[off + i] * h[i];
        o[j] = Math.tanh(s);
      }
      hs.push(o); h = o;
    }
    const outs = net.heads.map((L) => {
      const o = new Float64Array(L.nOut);
      for (let j = 0; j < L.nOut; j++) {
        let s = L.b[j];
        for (let i = 0, off = j * L.nIn; i < L.nIn; i++) s += L.W[off + i] * h[i];
        o[j] = s;
      }
      return o;
    });
    return { hs, outs };
  }
  // gOuts[k] is dLoss/dOutput for head k (null to skip). Gradients accumulate until adam().
  function backward(net, c, gOuts) {
    const top = c.hs[c.hs.length - 1];
    let d = new Float64Array(top.length);
    net.heads.forEach((L, k) => {
      const g = gOuts[k];
      if (!g) return;
      for (let j = 0; j < L.nOut; j++) {
        const gj = g[j], off = j * L.nIn;
        L.gb[j] += gj;
        for (let i = 0; i < L.nIn; i++) { L.gW[off + i] += gj * top[i]; d[i] += L.W[off + i] * gj; }
      }
    });
    for (let l = net.trunk.length - 1; l >= 0; l--) {
      const L = net.trunk[l], a = c.hs[l + 1], inp = c.hs[l], dn = l > 0 ? new Float64Array(L.nIn) : null;
      for (let j = 0; j < L.nOut; j++) {
        const dz = d[j] * (1 - a[j] * a[j]), off = j * L.nIn;
        L.gb[j] += dz;
        for (let i = 0; i < L.nIn; i++) { L.gW[off + i] += dz * inp[i]; if (dn) dn[i] += L.W[off + i] * dz; }
      }
      d = dn;
    }
  }
  function adam(net, n, lr, clip) {
    const Ls = [...net.trunk, ...net.heads], b1 = 0.9, b2 = 0.999;
    net.t++;
    let sq = 0;
    for (const L of Ls) { for (const g of L.gW) sq += (g / n) ** 2; for (const g of L.gb) sq += (g / n) ** 2; }
    const sc = Math.sqrt(sq) > clip ? clip / Math.sqrt(sq) : 1, c1 = 1 - b1 ** net.t, c2 = 1 - b2 ** net.t;
    const upd = (P, G, M, V) => {
      for (let i = 0; i < P.length; i++) {
        const g = (G[i] / n) * sc;
        M[i] = b1 * M[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g;
        P[i] -= (lr * (M[i] / c1)) / (Math.sqrt(V[i] / c2) + 1e-5);
        G[i] = 0;
      }
    };
    for (const L of Ls) { upd(L.W, L.gW, L.mW, L.vW); upd(L.b, L.gb, L.mb, L.vb); }
  }
  function softmax(z) {
    let m = -Infinity, s = 0;
    for (const v of z) m = Math.max(m, v);
    const p = new Float64Array(z.length);
    for (let k = 0; k < z.length; k++) { p[k] = Math.exp(z[k] - m); s += p[k]; }
    for (let k = 0; k < z.length; k++) p[k] /= s;
    return p;
  }
  function sample(p, r) { let u = r(); for (let k = 0; k < p.length; k++) { u -= p[k]; if (u <= 0) return k; } return p.length - 1; }
  // Test-time policy: the average of all heads (a single head for AC / A2C), acting greedily.
  function act(net, obs) {
    const c = forward(net, obs), avg = new Float64Array(c.outs[0].length);
    for (let h = 0; h < net.nHeads; h++) { const p = softmax(c.outs[h]); for (let k = 0; k < p.length; k++) avg[k] += p[k]; }
    let best = 0;
    for (let k = 1; k < avg.length; k++) if (avg[k] > avg[best]) best = k;
    return best;
  }

  /* ---------- Algorithms ----------
     All three share the network, optimizer, learning rate and step budget. Only these knobs differ. */
  const ALGOS = {
    ac: { name: 'Actor-Critic', short: 'AC', nEnvs: 1, nSteps: 1, heads: 1, normAdv: false, div: 0,
      blurb: 'Classic one-step actor-critic: one environment, an update after every step, TD error as the advantage.' },
    a2c: { name: 'Advantage Actor-Critic', short: 'A2C', nEnvs: 8, nSteps: 5, heads: 1, normAdv: true, div: 0,
      blurb: 'Eight environments in parallel, 5-step returns, normalized advantages, one synchronous update per rollout.' },
    da2c: { name: 'Diverse Advantage Actor-Critic', short: 'DA2C', nEnvs: 8, nSteps: 5, heads: 4, normAdv: true, div: 0.05,
      blurb: 'A2C with 4 policy heads on a shared trunk and critic. Each episode is driven by one head, every head learns from all transitions (importance-weighted), a KL bonus keeps heads apart early on (annealed to zero), and the test policy is the heads’ average.' },
  };
  const GAMMA = 0.99, ENT = 0.01, VCOEF = 0.5, CLIP = 0.5;

  /* ---------- Training-data schedules ---------- */
  const SCHEDULES = {
    uniform: { name: 'Uniform', blurb: 'Every training level is equally likely from the first step.' },
    curriculum: { name: 'Curriculum', blurb: 'Starts on the easiest 20% of levels and adds harder ones linearly until all are in by 60% of training.' },
    adaptive: { name: 'Adaptive curriculum', blurb: 'Starts on the easiest 20% and unlocks the next 10% whenever the agent’s recent score passes 0.7.' },
  };
  function makeSchedule(kind, levels, r) {
    const sorted = [...levels].sort((a, b) => a.d - b.d), recent = [];
    let frac = kind === 'uniform' ? 1 : 0.2;
    return {
      get frac() { return frac; },
      setProgress(p) { if (kind === 'curriculum') frac = Math.min(1, 0.2 + (0.8 * p) / 0.6); },
      pick() { return sorted[Math.floor(r() * Math.max(1, Math.ceil(frac * sorted.length)))]; },
      report(score) {
        if (kind !== 'adaptive' || frac >= 1) return;
        recent.push(score);
        if (recent.length < 20) return;
        if (mean(recent) >= 0.7) { frac = Math.min(1, frac + 0.1); recent.length = 0; } else recent.shift();
      },
    };
  }

  /* ---------- Data splits: identical for every arm and seed ---------- */
  function makeData(cfg) {
    const E = ENVS[cfg.env], split = (name, n, lo, hi) =>
      Array.from({ length: n }, (_, i) => {
        const s = mix(cfg.dataSeed, name.length * 7919, i), u = rng(s)();
        return { ...E.level(s, lerp(lo, hi, u)), split: name };
      });
    const train = split('seen', cfg.nTrain, 0, cfg.trainMax);
    const unseen = split('unseen', cfg.nEval, 0, cfg.trainMax);
    const harder = split('harder', cfg.nEval, cfg.trainMax, 1);
    const seen = train.slice(0, cfg.nEval);
    return { train, seen, unseen, harder, probeUnseen: unseen.slice(0, 12), probeHarder: harder.slice(0, 12) };
  }

  function* evaluate(net, E, levels, out) {
    for (const lv of levels) {
      const env = E.create(lv, rng(mix(lv.seed, 0xE7A1)));
      let obs = env.reset();
      for (;;) { const res = env.step(act(net, obs)); if (res.term || res.trunc) break; obs = res.obs; }
      out.push({ split: lv.split, d: lv.d, score: env.score() });
      yield;
    }
  }

  // One training run. Yields often so a browser can time-slice it; emit() receives curve points.
  function* trainRun(spec, cfg, data, emit) {
    const E = ENVS[cfg.env], A = ALGOS[spec.algo], t0 = Date.now();
    const net = makeNet(E.obsDim, cfg.hidden, A.heads, E.nAct, rng(mix(spec.seed, 101)));
    const r = rng(mix(spec.seed, 202, spec.algo.length, spec.schedule.length));
    const sched = makeSchedule(spec.schedule, data.train, r);
    const spawn = () => { const lv = sched.pick(), env = E.create(lv, r); return { env, obs: env.reset(), head: (r() * A.heads) | 0 }; };
    const slots = Array.from({ length: A.nEnvs }, spawn), recent = [], curve = [], budget = cfg.steps, every = budget / cfg.curvePoints;
    let t = 0, nextEval = 0, episodes = 0;
    const probe = function* () {
      const out = [];
      yield* evaluate(net, E, data.probeUnseen, out);
      yield* evaluate(net, E, data.probeHarder, out);
      const pt = { t, train: recent.length ? mean(recent) : 0, unseen: mean(out.filter((o) => o.split === 'unseen').map((o) => o.score)), harder: mean(out.filter((o) => o.split === 'harder').map((o) => o.score)), frac: sched.frac };
      curve.push(pt); emit?.({ type: 'curve', spec, point: pt });
    };
    while (t < budget) {
      if (t >= nextEval) { yield* probe(); nextEval += every; }
      sched.setProgress(t / budget);
      const beta = A.div * Math.max(0, 1 - t / (0.75 * budget)), traj = slots.map(() => []);
      for (let k = 0; k < A.nSteps; k++) {
        for (let i = 0; i < slots.length; i++) {
          const s = slots[i], c = forward(net, s.obs), a = sample(softmax(c.outs[s.head]), r), res = s.env.step(a);
          const tr = { c, a, rew: res.r, v: c.outs[A.heads][0], head: s.head, end: false, boot: 0 };
          traj[i].push(tr); t++;
          if (res.term || res.trunc) {
            tr.end = true;
            if (res.trunc) tr.boot = forward(net, res.obs).outs[A.heads][0];
            const sc = s.env.score();
            recent.push(sc); if (recent.length > 50) recent.shift();
            sched.report(sc); episodes++;
            slots[i] = spawn();
          } else s.obs = res.obs;
        }
      }
      const items = [];
      traj.forEach((tj, i) => {
        let R = forward(net, slots[i].obs).outs[A.heads][0];
        for (let k = tj.length - 1; k >= 0; k--) { const tr = tj[k]; R = tr.rew + GAMMA * (tr.end ? tr.boot : R); tr.ret = R; tr.adv = R - tr.v; items.push(tr); }
      });
      if (A.normAdv && items.length > 1) {
        const m = mean(items.map((x) => x.adv)), s = sd(items.map((x) => x.adv)) + 1e-8;
        for (const x of items) x.adv = (x.adv - m) / s;
      }
      for (const tr of items) {
        const g = new Array(A.heads + 1).fill(null), probs = [];
        for (let h = 0; h < A.heads; h++) probs.push(softmax(tr.c.outs[h]));
        // Every head learns from every transition; heads that did not act are weighted by a truncated
        // importance ratio min(1, pi_h(a) / pi_actor(a)), as in ACER / V-trace.
        const pb = probs[tr.head][tr.a];
        probs.forEach((p, h) => {
          const w = h === tr.head ? 1 : Math.min(1, p[tr.a] / (pb + 1e-12)), gl = new Float64Array(E.nAct);
          let H = 0;
          for (const pk of p) H -= pk * Math.log(pk + 1e-12);
          for (let k = 0; k < p.length; k++) gl[k] = w * tr.adv * (p[k] - (k === tr.a ? 1 : 0)) + ENT * p[k] * (Math.log(p[k] + 1e-12) + H);
          g[h] = gl;
        });
        if (beta > 0) {
          // Diversity bonus: push each head's KL from the (fixed) head average up.
          const avg = new Float64Array(E.nAct);
          for (const q of probs) for (let k = 0; k < q.length; k++) avg[k] += q[k] / A.heads;
          probs.forEach((q, h) => {
            let kl = 0;
            for (let k = 0; k < q.length; k++) kl += q[k] * (Math.log(q[k] + 1e-12) - Math.log(avg[k] + 1e-12));
            const gh = g[h];
            for (let k = 0; k < q.length; k++) gh[k] -= beta * q[k] * (Math.log(q[k] + 1e-12) - Math.log(avg[k] + 1e-12) - kl);
          });
        }
        g[A.heads] = [VCOEF * (tr.v - tr.ret)];
        backward(net, tr.c, g);
      }
      adam(net, items.length, cfg.lr, CLIP);
      yield;
    }
    yield* probe();
    const out = [];
    yield* evaluate(net, E, data.seen, out);
    yield* evaluate(net, E, data.unseen, out);
    yield* evaluate(net, E, data.harder, out);
    const by = (s) => mean(out.filter((o) => o.split === s).map((o) => o.score));
    const seen = by('seen'), unseen = by('unseen'), harder = by('harder');
    return { ...spec, arm: armKey(spec), seen, unseen, harder, gap: seen - unseen, gen: (unseen + harder) / 2, curve, levels: out, episodes, secs: (Date.now() - t0) / 1000 };
  }

  const armKey = (s) => `${s.algo}|${s.schedule}`;
  const armName = (s) => `${ALGOS[s.algo].short} + ${SCHEDULES[s.schedule].name}`;

  const DEFAULTS = {
    cartpole: { steps: 60000, nTrain: 32, nEval: 40, trainMax: 0.5, lr: 0.001 },
    maze: { steps: 120000, nTrain: 64, nEval: 60, trainMax: 0.5, lr: 0.001 },
  };
  function config(over = {}) {
    const env = over.env || 'cartpole';
    return { env, algos: ['ac', 'a2c', 'da2c'], schedules: ['uniform', 'curriculum'], seeds: 3, dataSeed: 7, hidden: [64, 64], curvePoints: 15, ...DEFAULTS[env], ...over };
  }

  // The black box: same data, same budget, same evaluation for every (algorithm × schedule × seed).
  function* runExperiment(cfgIn, emit) {
    const cfg = config(cfgIn), data = makeData(cfg), runs = [];
    const specs = [];
    for (let s = 0; s < cfg.seeds; s++) for (const algo of cfg.algos) for (const schedule of cfg.schedules) specs.push({ algo, schedule, seed: s + 1 });
    emit?.({ type: 'start', cfg, specs, data });
    for (const [i, spec] of specs.entries()) {
      emit?.({ type: 'run', index: i, total: specs.length, spec });
      const res = yield* trainRun(spec, cfg, data, emit);
      runs.push(res);
      emit?.({ type: 'done', index: i, total: specs.length, result: res, summary: summarize(runs, cfg) });
    }
    return { cfg, runs, summary: summarize(runs, cfg) };
  }

  /* ---------- Statistics ---------- */
  const T95 = [12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13, 2.12, 2.11, 2.10, 2.09, 2.09];
  const tcrit = (df) => (df < 1 ? Infinity : df <= 20 ? T95[Math.max(0, Math.round(df) - 1)] : df <= 30 ? 2.05 : 1.96);
  function stat(xs) { const m = mean(xs), s = sd(xs); return { mean: m, sd: s, n: xs.length, ci: xs.length > 1 ? (tcrit(xs.length - 1) * s) / Math.sqrt(xs.length) : NaN }; }
  // Welch's t-test at 95%: is a better than b beyond seed noise?
  function separated(a, b) {
    if (a.length < 2 || b.length < 2) return null;
    const va = sd(a) ** 2 / a.length, vb = sd(b) ** 2 / b.length, se = Math.sqrt(va + vb);
    if (se === 0) return mean(a) !== mean(b);
    const df = (va + vb) ** 2 / ((va * va) / (a.length - 1) + (vb * vb) / (b.length - 1));
    return Math.abs(mean(a) - mean(b)) / se > tcrit(df);
  }
  function summarize(runs, cfg) {
    const arms = new Map();
    for (const r of runs) {
      if (!arms.has(r.arm)) arms.set(r.arm, { arm: r.arm, algo: r.algo, schedule: r.schedule, name: armName(r), runs: [] });
      arms.get(r.arm).runs.push(r);
    }
    const rows = [...arms.values()].map((a) => {
      const f = (k) => stat(a.runs.map((r) => r[k]));
      return { ...a, seen: f('seen'), unseen: f('unseen'), harder: f('harder'), gap: f('gap'), gen: f('gen') };
    }).sort((x, y) => y.gen.mean - x.gen.mean);
    const genOf = (pred) => runs.filter(pred).map((r) => r.gen);
    const effects = [];
    const algos = cfg.algos.filter((a) => runs.some((r) => r.algo === a)), scheds = cfg.schedules.filter((s) => runs.some((r) => r.schedule === s));
    for (const s of scheds.filter((s) => s !== 'uniform')) if (scheds.includes('uniform')) {
      const a = genOf((r) => r.schedule === s), b = genOf((r) => r.schedule === 'uniform');
      effects.push({ label: `${SCHEDULES[s].name} vs Uniform`, delta: mean(a) - mean(b), sig: separated(a, b) });
    }
    if (algos.includes('da2c') && algos.includes('a2c')) {
      const a = genOf((r) => r.algo === 'da2c'), b = genOf((r) => r.algo === 'a2c');
      effects.push({ label: 'Diversity (DA2C vs A2C)', delta: mean(a) - mean(b), sig: separated(a, b) });
    }
    // Head-to-head: diverse training alone vs curriculum alone, each on top of A2C.
    if (algos.includes('da2c') && algos.includes('a2c') && scheds.includes('uniform')) for (const sc of scheds.filter((x) => x !== 'uniform')) {
      const a = genOf((r) => r.algo === 'da2c' && r.schedule === 'uniform'), b = genOf((r) => r.algo === 'a2c' && r.schedule === sc);
      if (a.length && b.length) effects.push({ label: `Diverse training vs ${SCHEDULES[sc].name} (DA2C + Uniform vs A2C + ${SCHEDULES[sc].name})`, delta: mean(a) - mean(b), sig: separated(a, b) });
    }
    if (algos.includes('a2c') && algos.includes('ac')) {
      const a = genOf((r) => r.algo === 'a2c'), b = genOf((r) => r.algo === 'ac');
      effects.push({ label: 'Batched advantage (A2C vs AC)', delta: mean(a) - mean(b), sig: separated(a, b) });
    }
    const best = rows[0], next = rows[1];
    const verdict = best && next ? { best: best.name, runnerUp: next.name, sig: separated(best.runs.map((r) => r.gen), next.runs.map((r) => r.gen)) } : best ? { best: best.name } : null;
    return { rows, effects, verdict };
  }

  return { ENVS, ALGOS, SCHEDULES, DEFAULTS, config, makeData, runExperiment, summarize, armName, rng };
}
const RL = RLFactory();
// Source for a Blob worker that runs one experiment off the main thread and streams its events back.
RL.workerSource = () => `const RL = (${RLFactory})();
onmessage = (m) => {
  const it = RL.runExperiment(m.data, (e) => postMessage(e.type === 'start' ? { type: 'start', cfg: e.cfg, specs: e.specs } : e.type === 'done' ? { type: 'done', index: e.index, total: e.total, result: e.result } : e));
  let s; while (!(s = it.next()).done);
  postMessage({ type: 'finished' });
};`;
if (typeof module !== 'undefined') module.exports = RL;
