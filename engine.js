/* Tiny neural-network engine: dense layers, backprop, SGD/Momentum/Adam. No dependencies. */
const Engine = (() => {
  function rng(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function gauss(r) { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); }
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const c2 = (v) => clamp(v, -1, 1);

  const GEN = {
    blobs(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, cx = c ? 0.42 : -0.42, cy = c ? 0.38 : -0.38;
        pts.push({ x: c2(cx + gauss(r) * noise), y: c2(cy + gauss(r) * noise), label: c });
      }
      return pts;
    },
    xor(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        let x = r() * 2 - 1, y = r() * 2 - 1;
        x += x > 0 ? 0.06 : -0.06; y += y > 0 ? 0.06 : -0.06;
        const label = x * y > 0 ? 1 : 0;
        pts.push({ x: c2(x + gauss(r) * noise), y: c2(y + gauss(r) * noise), label });
      }
      return pts;
    },
    circle(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, rad = c ? r() * 0.42 : 0.62 + r() * 0.33, a = r() * Math.PI * 2;
        pts.push({ x: c2(rad * Math.cos(a) + gauss(r) * noise), y: c2(rad * Math.sin(a) + gauss(r) * noise), label: c });
      }
      return pts;
    },
    spiral(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, t = r(), rad = 0.06 + t * 0.88, a = t * 2.6 * Math.PI + c * Math.PI;
        pts.push({ x: c2(rad * Math.cos(a) + gauss(r) * noise), y: c2(rad * Math.sin(a) + gauss(r) * noise), label: c });
      }
      return pts;
    },
    moons(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const c = i % 2, a = r() * Math.PI;
        let x = c ? 1 - Math.cos(a) : Math.cos(a), y = c ? 0.5 - Math.sin(a) : Math.sin(a);
        x = (x - 0.5) * 0.62; y = (y - 0.25) * 0.62;
        pts.push({ x: c2(x + gauss(r) * noise), y: c2(y + gauss(r) * noise), label: c });
      }
      return pts;
    },
    sine(n, noise, r) {
      const pts = [];
      for (let i = 0; i < n; i++) {
        const x = r() * 2 - 1;
        pts.push({ x, y: 0.75 * Math.sin(3.2 * x) + gauss(r) * noise, label: 0 });
      }
      for (const p of pts) p.label = p.y;
      return pts;
    },
  };

  function makeDataset(spec) {
    return {
      train: GEN[spec.kind](spec.nTrain, spec.noise, rng(spec.seed)),
      test: GEN[spec.kind](spec.nTest, spec.noise, rng(spec.seed + 1000)),
    };
  }

  const ACT = {
    relu: [(z) => (z > 0 ? z : 0), (z) => (z > 0 ? 1 : 0)],
    tanh: [Math.tanh, (z, a) => 1 - a * a],
    sigmoid: [(z) => 1 / (1 + Math.exp(-z)), (z, a) => a * (1 - a)],
    linear: [(z) => z, () => 1],
  };

  function createNet(sizes, acts, seed = 42) {
    const r = rng(seed), layers = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const nIn = sizes[l], nOut = sizes[l + 1], act = acts[l];
      const scale = act === 'relu' ? Math.sqrt(6 / nIn) : Math.sqrt(6 / (nIn + nOut));
      const W = new Float64Array(nIn * nOut);
      for (let i = 0; i < W.length; i++) W[i] = (r() * 2 - 1) * scale;
      const z = () => new Float64Array(nOut);
      layers.push({
        nIn, nOut, act, W, b: new Float64Array(nOut).fill(act === 'relu' ? 0.01 : 0),
        gW: new Float64Array(nIn * nOut), gb: z(), mW: new Float64Array(nIn * nOut), vW: new Float64Array(nIn * nOut),
        mb: z(), vb: z(), z: z(), a: z(), d: z(), in: null,
      });
    }
    return { sizes, layers, t: 0 };
  }

  function forward(net, x) {
    let input = x;
    for (const ly of net.layers) {
      const soft = ly.act === 'softmax', f = soft ? null : ACT[ly.act][0];
      for (let o = 0; o < ly.nOut; o++) {
        let s = ly.b[o];
        const off = o * ly.nIn;
        for (let i = 0; i < ly.nIn; i++) s += ly.W[off + i] * input[i];
        ly.z[o] = s; if (!soft) ly.a[o] = f(s);
      }
      if (soft) {
        let m = -Infinity, sum = 0;
        for (let o = 0; o < ly.nOut; o++) m = Math.max(m, ly.z[o]);
        for (let o = 0; o < ly.nOut; o++) { ly.a[o] = Math.exp(ly.z[o] - m); sum += ly.a[o]; }
        for (let o = 0; o < ly.nOut; o++) ly.a[o] /= sum;
      }
      ly.in = input; input = ly.a;
    }
    return input;
  }

  function backward(net, target) {
    const Ls = net.layers, n = Ls.length;
    const out = Ls[n - 1];
    // sigmoid/softmax + cross-entropy and linear + MSE all reduce to (prediction - target)
    if (out.act === 'softmax') for (let k = 0; k < out.nOut; k++) out.d[k] = out.a[k] - (k === target ? 1 : 0);
    else out.d[0] = out.a[0] - target;
    for (let l = n - 1; l >= 0; l--) {
      const ly = Ls[l];
      if (l < n - 1) {
        const nx = Ls[l + 1], df = ACT[ly.act][1];
        for (let i = 0; i < ly.nOut; i++) {
          let s = 0;
          for (let o = 0; o < nx.nOut; o++) s += nx.W[o * nx.nIn + i] * nx.d[o];
          ly.d[i] = s * df(ly.z[i], ly.a[i]);
        }
      }
      for (let o = 0; o < ly.nOut; o++) {
        const d = ly.d[o], off = o * ly.nIn;
        ly.gb[o] += d;
        for (let i = 0; i < ly.nIn; i++) ly.gW[off + i] += d * ly.in[i];
      }
    }
  }

  function update(P, G, M, V, n, o, l2, net) {
    const { optimizer, lr } = o, b1 = 0.9, b2 = 0.999;
    const c1 = 1 - Math.pow(b1, net.t), c2b = 1 - Math.pow(b2, net.t);
    for (let i = 0; i < P.length; i++) {
      const g = G[i] / n + l2 * P[i];
      if (optimizer === 'sgd') P[i] -= lr * g;
      else if (optimizer === 'momentum') { M[i] = 0.9 * M[i] + g; P[i] -= lr * M[i]; }
      else {
        M[i] = b1 * M[i] + (1 - b1) * g; V[i] = b2 * V[i] + (1 - b2) * g * g;
        P[i] -= (lr * (M[i] / c1)) / (Math.sqrt(V[i] / c2b) + 1e-8);
      }
      G[i] = 0;
    }
  }

  function step(net, o, n) {
    net.t++;
    for (const ly of net.layers) {
      update(ly.W, ly.gW, ly.mW, ly.vW, n, o, o.l2 || 0, net);
      update(ly.b, ly.gb, ly.mb, ly.vb, n, o, 0, net);
    }
  }

  function trainEpoch(net, X, Y, o, r) {
    const n = X.length, idx = Array.from({ length: n }, (_, i) => i);
    for (let i = n - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
    const bs = o.batchSize === 'full' ? n : Math.max(1, Math.min(n, o.batchSize));
    for (let s = 0; s < n; s += bs) {
      const end = Math.min(n, s + bs);
      for (let k = s; k < end; k++) { forward(net, X[idx[k]]); backward(net, Y[idx[k]]); }
      step(net, o, end - s);
    }
  }

  // task: 'cls' (binary, sigmoid), 'multi' (softmax, Y = class index), 'reg' (linear). Pass K to get a confusion matrix.
  function evaluate(net, X, Y, task, K = 0) {
    let loss = 0, correct = 0, mean = 0, sst = 0;
    const confusion = K ? Array.from({ length: K }, () => new Array(K).fill(0)) : null;
    if (task === 'reg') { for (const y of Y) mean += y; mean /= Y.length; }
    for (let i = 0; i < X.length; i++) {
      const out = forward(net, X[i]), y = Y[i];
      if (task === 'cls') {
        const p = out[0], q = Math.min(1 - 1e-7, Math.max(1e-7, p));
        loss -= y * Math.log(q) + (1 - y) * Math.log(1 - q);
        if ((p >= 0.5 ? 1 : 0) === y) correct++;
      } else if (task === 'multi') {
        let best = 0;
        for (let k = 1; k < out.length; k++) if (out[k] > out[best]) best = k;
        loss -= Math.log(Math.max(1e-7, out[y]));
        if (best === y) correct++;
        if (confusion) confusion[y][best]++;
      } else { const p = out[0]; loss += (p - y) * (p - y); sst += (y - mean) * (y - mean); }
    }
    loss /= X.length;
    const score = task === 'reg' ? 1 - (loss * X.length) / (sst || 1) : correct / X.length;
    return { loss, score, confusion };
  }

  const paramCount = (sizes) => sizes.slice(1).reduce((s, n, i) => s + n * sizes[i] + n, 0);

  return { rng, makeDataset, createNet, forward, trainEpoch, evaluate, paramCount, ACTS: Object.keys(ACT), predict1: (net, x) => forward(net, x)[0] };
})();
