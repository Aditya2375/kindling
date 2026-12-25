// A small reverse-mode autograd over dense tensors.
// Every op writes its own gradient rule; nothing is inferred.
// Shapes are explicit: a tensor is a flat Float32Array plus [rows, cols].

// Storage dtype. Training runs in float32; the gradient check switches to
// float64 so finite differences are not swamped by rounding.
let DTYPE = Float32Array;
export function useFloat64(on) { DTYPE = on ? Float64Array : Float32Array; }
const arr = (n) => new DTYPE(n);

export class Tensor {
  constructor(data, shape, parents = [], backward = null) {
    this.data = data;
    this.shape = shape;
    this.grad = arr(data.length);
    this.parents = parents;
    this._backward = backward;
  }
  get rows() { return this.shape[0]; }
  get cols() { return this.shape[1]; }
}

export function zeros(rows, cols) {
  return new Tensor(arr(rows * cols), [rows, cols]);
}

// Deterministic PRNG so a seed reproduces a run exactly.
export function rng(seed) {
  let a = seed >>> 0;
  return function next() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function normal(rand, std) {
  // Box-Muller; returns one sample per call.
  let u = 0, v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v) * std;
}

export function param(rows, cols, std, rand) {
  const t = zeros(rows, cols);
  for (let i = 0; i < t.data.length; i++) t.data[i] = normal(rand, std);
  return t;
}

export function constant(rows, cols, value) {
  const t = zeros(rows, cols);
  t.data.fill(value);
  // Gains and biases are not decayed: pulling a layer-norm gain toward zero
  // fights the normalisation it exists to provide.
  t.noDecay = true;
  return t;
}

export function matmul(a, b) {
  const m = a.shape[0], k = a.shape[1], n = b.shape[1];
  if (b.shape[0] !== k) throw new Error(`matmul ${a.shape} x ${b.shape}`);
  const out = arr(m * n);
  const A = a.data, B = b.data;
  for (let i = 0; i < m; i++) {
    const arow = i * k, orow = i * n;
    for (let p = 0; p < k; p++) {
      const av = A[arow + p];
      if (av === 0) continue;
      const brow = p * n;
      for (let j = 0; j < n; j++) out[orow + j] += av * B[brow + j];
    }
  }
  return new Tensor(out, [m, n], [a, b], (g) => {
    // dA = g @ B^T ; dB = A^T @ g
    for (let i = 0; i < m; i++) {
      const orow = i * n, arow = i * k;
      for (let j = 0; j < n; j++) {
        const gv = g[orow + j];
        if (gv === 0) continue;
        const brow = j;
        for (let p = 0; p < k; p++) a.grad[arow + p] += gv * B[p * n + j];
      }
    }
    for (let i = 0; i < m; i++) {
      const orow = i * n, arow = i * k;
      for (let p = 0; p < k; p++) {
        const av = A[arow + p];
        if (av === 0) continue;
        const brow = p * n;
        for (let j = 0; j < n; j++) b.grad[brow + j] += av * g[orow + j];
      }
    }
  });
}

// a @ b^T. Used for the output head, which shares weights with the token table.
export function matmulT(a, b) {
  const m = a.shape[0], k = a.shape[1], n = b.shape[0];
  if (b.shape[1] !== k) throw new Error(`matmulT ${a.shape} x ${b.shape}`);
  const out = arr(m * n);
  const A = a.data, B = b.data;
  for (let i = 0; i < m; i++) {
    const arow = i * k, orow = i * n;
    for (let p = 0; p < k; p++) {
      const av = A[arow + p];
      if (av === 0) continue;
      for (let j = 0; j < n; j++) out[orow + j] += av * B[j * k + p];
    }
  }
  return new Tensor(out, [m, n], [a, b], (g) => {
    for (let i = 0; i < m; i++) {
      const arow = i * k, orow = i * n;
      for (let j = 0; j < n; j++) {
        const gv = g[orow + j];
        if (gv === 0) continue;
        for (let p = 0; p < k; p++) b.grad[j * k + p] += A[arow + p] * gv;
      }
    }
    for (let i = 0; i < m; i++) {
      const arow = i * k, orow = i * n;
      for (let p = 0; p < k; p++) {
        let acc = 0;
        for (let j = 0; j < n; j++) acc += g[orow + j] * B[j * k + p];
        a.grad[arow + p] += acc;
      }
    }
  });
}

export function addBias(x, b) {
  const [m, n] = x.shape;
  if (b.shape[0] !== 1 || b.shape[1] !== n) throw new Error(`addBias ${x.shape} + ${b.shape}`);
  const out = arr(m * n);
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < n; j++) out[i * n + j] = x.data[i * n + j] + b.data[j];
  }
  return new Tensor(out, [m, n], [x, b], (g) => {
    for (let i = 0; i < m; i++) {
      for (let j = 0; j < n; j++) {
        x.grad[i * n + j] += g[i * n + j];
        b.grad[j] += g[i * n + j];
      }
    }
  });
}

export function add(a, b) {
  const n = a.data.length;
  const out = arr(n);
  for (let i = 0; i < n; i++) out[i] = a.data[i] + b.data[i];
  return new Tensor(out, a.shape, [a, b], (g) => {
    for (let i = 0; i < n; i++) { a.grad[i] += g[i]; b.grad[i] += g[i]; }
  });
}

export function layernorm(x, gain, bias, eps = 1e-5) {
  const [m, n] = x.shape;
  const out = arr(m * n);
  const xhat = arr(m * n);
  const rstd = arr(m);
  for (let i = 0; i < m; i++) {
    let sum = 0;
    for (let j = 0; j < n; j++) sum += x.data[i * n + j];
    const mean = sum / n;
    let vsum = 0;
    for (let j = 0; j < n; j++) { const d = x.data[i * n + j] - mean; vsum += d * d; }
    const rs = 1 / Math.sqrt(vsum / n + eps);
    rstd[i] = rs;
    for (let j = 0; j < n; j++) {
      const xh = (x.data[i * n + j] - mean) * rs;
      xhat[i * n + j] = xh;
      out[i * n + j] = xh * gain.data[j] + bias.data[j];
    }
  }
  return new Tensor(out, [m, n], [x, gain, bias], (g) => {
    const dxh = arr(n);
    for (let i = 0; i < m; i++) {
      let meanDxh = 0, meanDxhXhat = 0;
      for (let j = 0; j < n; j++) {
        const gv = g[i * n + j];
        const d = gv * gain.data[j];
        dxh[j] = d;
        meanDxh += d;
        meanDxhXhat += d * xhat[i * n + j];
      }
      meanDxh /= n;
      meanDxhXhat /= n;
      for (let j = 0; j < n; j++) gain.grad[j] += g[i * n + j] * xhat[i * n + j];
      for (let j = 0; j < n; j++) bias.grad[j] += g[i * n + j];
      for (let j = 0; j < n; j++) {
        x.grad[i * n + j] += rstd[i] * (dxh[j] - meanDxh - xhat[i * n + j] * meanDxhXhat);
      }
    }
  });
}

const GELU_C = Math.sqrt(2 / Math.PI);
const GELU_K = 0.044715;

export function gelu(x) {
  const n = x.data.length;
  const out = arr(n);
  const tanhU = arr(n);
  for (let i = 0; i < n; i++) {
    const v = x.data[i];
    const u = GELU_C * (v + GELU_K * v * v * v);
    const t = Math.tanh(u);
    tanhU[i] = t;
    out[i] = 0.5 * v * (1 + t);
  }
  return new Tensor(out, x.shape, [x], (g) => {
    for (let i = 0; i < n; i++) {
      const v = x.data[i], t = tanhU[i];
      const du = GELU_C * (1 + 3 * GELU_K * v * v);
      const dy = 0.5 * (1 + t) + 0.5 * v * (1 - t * t) * du;
      x.grad[i] += g[i] * dy;
    }
  });
}

// Causal multi-head self-attention. q, k, v are [T, nHead*headDim].
export function attention(q, k, v, nHead) {
  const T = q.shape[0];
  const C = q.shape[1];
  const headDim = C / nHead;
  if (C % nHead !== 0) throw new Error('heads must divide channels');
  const out = arr(T * C);
  const probs = arr(nHead * T * T);
  const scale = 1 / Math.sqrt(headDim);
  for (let h = 0; h < nHead; h++) {
    const off = h * headDim;
    for (let t = 0; t < T; t++) {
      let maxScore = -Infinity;
      const row = (h * T + t) * T;
      for (let s = 0; s <= t; s++) {
        let dot = 0;
        for (let d = 0; d < headDim; d++) dot += q.data[t * C + off + d] * k.data[s * C + off + d];
        const score = dot * scale;
        probs[row + s] = score;
        if (score > maxScore) maxScore = score;
      }
      let denom = 0;
      for (let s = 0; s <= t; s++) {
        const e = Math.exp(probs[row + s] - maxScore);
        probs[row + s] = e;
        denom += e;
      }
      for (let s = 0; s <= t; s++) probs[row + s] /= denom;
      for (let s = t + 1; s < T; s++) probs[row + s] = 0;
      for (let d = 0; d < headDim; d++) {
        let acc = 0;
        for (let s = 0; s <= t; s++) acc += probs[row + s] * v.data[s * C + off + d];
        out[t * C + off + d] = acc;
      }
    }
  }
  const result = new Tensor(out, [T, C], [q, k, v], (g) => {
    for (let h = 0; h < nHead; h++) {
      const off = h * headDim;
      for (let t = 0; t < T; t++) {
        const row = (h * T + t) * T;
        // dP = dOut @ V^T
        const dP = arr(T);
        for (let s = 0; s <= t; s++) {
          let acc = 0;
          for (let d = 0; d < headDim; d++) acc += g[t * C + off + d] * v.data[s * C + off + d];
          dP[s] = acc;
        }
        let dot = 0;
        for (let s = 0; s <= t; s++) dot += dP[s] * probs[row + s];
        for (let s = 0; s <= t; s++) {
          const dS = probs[row + s] * (dP[s] - dot);
          for (let d = 0; d < headDim; d++) {
            v.grad[s * C + off + d] += probs[row + s] * g[t * C + off + d];
            q.grad[t * C + off + d] += dS * k.data[s * C + off + d] * scale;
            k.grad[s * C + off + d] += dS * q.data[t * C + off + d] * scale;
          }
        }
      }
    }
  });
  // Kept for the visualiser; never touched by the backward pass.
  result.probs = probs;
  result.nHead = nHead;
  result.headDim = headDim;
  return result;
}

// Gather rows of a weight matrix: w [V, d], idx [T] -> [T, d]
export function embed(w, idx) {
  const T = idx.length;
  const d = w.shape[1];
  const out = arr(T * d);
  for (let t = 0; t < T; t++) {
    const row = idx[t] * d;
    for (let j = 0; j < d; j++) out[t * d + j] = w.data[row + j];
  }
  return new Tensor(out, [T, d], [w], (g) => {
    for (let t = 0; t < T; t++) {
      const row = idx[t] * d;
      for (let j = 0; j < d; j++) w.grad[row + j] += g[t * d + j];
    }
  });
}

export function crossEntropy(logits, targets) {
  const [T, V] = logits.shape;
  const probs = arr(T * V);
  let loss = 0;
  for (let t = 0; t < T; t++) {
    let maxv = -Infinity;
    for (let j = 0; j < V; j++) if (logits.data[t * V + j] > maxv) maxv = logits.data[t * V + j];
    let sum = 0;
    for (let j = 0; j < V; j++) {
      const e = Math.exp(logits.data[t * V + j] - maxv);
      probs[t * V + j] = e;
      sum += e;
    }
    for (let j = 0; j < V; j++) probs[t * V + j] /= sum;
    loss += -Math.log(Math.max(probs[t * V + targets[t]], 1e-12));
  }
  loss /= T;
  return new Tensor(arr([loss]), [1, 1], [logits], (g) => {
    const gv = g[0] / T;
    for (let t = 0; t < T; t++) {
      for (let j = 0; j < V; j++) {
        logits.grad[t * V + j] += gv * (probs[t * V + j] - (j === targets[t] ? 1 : 0));
      }
    }
  });
}

export function backward(root) {
  const topo = [];
  const seen = new Set();
  const visit = (t) => {
    if (seen.has(t)) return;
    seen.add(t);
    for (const p of t.parents) visit(p);
    topo.push(t);
  };
  visit(root);
  for (const t of topo) t.grad.fill(0);
  root.grad[0] = 1;
  for (let i = topo.length - 1; i >= 0; i--) {
    const t = topo[i];
    if (t._backward) t._backward(t.grad);
  }
  return topo.length;
}

export class Adam {
  constructor(params, { lr = 3e-3, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, weightDecay = 0.01 } = {}) {
    this.params = params;
    this.lr = lr;
    this.b1 = beta1;
    this.b2 = beta2;
    this.eps = eps;
    this.wd = weightDecay;
    this.t = 0;
    this.m = params.map((p) => arr(p.data.length));
    this.v = params.map((p) => arr(p.data.length));
  }

  step(gradClip = 1.0) {
    this.t += 1;
    let norm = 0;
    for (const p of this.params) for (let i = 0; i < p.data.length; i++) norm += p.grad[i] * p.grad[i];
    norm = Math.sqrt(norm);
    const clip = norm > gradClip ? gradClip / (norm + 1e-12) : 1;
    const bc1 = 1 - Math.pow(this.b1, this.t);
    const bc2 = 1 - Math.pow(this.b2, this.t);
    for (let k = 0; k < this.params.length; k++) {
      const p = this.params[k], m = this.m[k], v = this.v[k];
      for (let i = 0; i < p.data.length; i++) {
        const g = p.grad[i] * clip + (p.noDecay ? 0 : this.wd * p.data[i]);
        m[i] = this.b1 * m[i] + (1 - this.b1) * g;
        v[i] = this.b2 * v[i] + (1 - this.b2) * g * g;
        p.data[i] -= this.lr * (m[i] / bc1) / (Math.sqrt(v[i] / bc2) + this.eps);
      }
    }
    return norm;
  }
}
