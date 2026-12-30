// A decoder-only transformer, built op by op on the tape.
// No library: the forward pass is written out, and every gradient comes from tape.js.

import {
  Tensor, Adam, add, addBias, attention, crossEntropy, embed, gelu,
  layernorm, matmul, matmulT, normal, param, constant, rng, zeros, backward,
} from './tape.js';

export const CONFIGS = {
  small: { ctx: 48, dModel: 96, nHead: 4, nLayer: 2, mlpMult: 4 },
  medium: { ctx: 64, dModel: 128, nHead: 4, nLayer: 3, mlpMult: 4 },
};

// Words and punctuation, not characters. The vocabulary ships in the checkpoint
// manifest, so the page encodes text exactly the way the weights were trained.
const TOKEN_RE = /[A-Za-z]+(?:'[A-Za-z]+)*|[.,;:!?"“”‘’—–-]|\n\n/g;
const PUNCT = /^[.,;:!?"“”‘’—–-]$/;

export function tokenize(text) {
  return String(text).match(TOKEN_RE) || [];
}

// Used only when there is no checkpoint: build a vocabulary from a corpus by
// frequency, with the same 4,000-word budget the shipped model uses.
export function vocabFrom(text, size = 4000) {
  const counts = new Map();
  for (const t of tokenize(text)) counts.set(t, (counts.get(t) || 0) + 1);
  return Array.from(counts.entries()).sort((a, b) => b[1] - a[1]).slice(0, size).map(([w]) => w).concat(['<unk>']);
}

export class Tokenizer {
  constructor(words) {
    this.words = words;
    this.vocab = words.length;
    this.stoi = new Map(words.map((w, i) => [w, i]));
    this.unk = this.stoi.has('<unk>') ? this.stoi.get('<unk>') : 0;
  }
  encode(text) {
    const out = [];
    for (const t of tokenize(text)) {
      const id = this.stoi.get(t);
      out.push(id === undefined ? this.unk : id);
    }
    return out;
  }
  decode(ids) {
    let s = '';
    for (const id of ids) {
      const w = this.words[id];
      if (w === undefined) continue;
      if (w === '\n\n') s += '\n\n';
      else if (PUNCT.test(w)) s += w;
      else s += (s && !s.endsWith('\n') ? ' ' : '') + w;
    }
    return s;
  }
}

export class GPT {
  constructor(vocab, cfg, seed = 1337) {
    this.vocab = vocab;
    this.cfg = cfg;
    const rand = rng(seed);
    const d = cfg.dModel;
    const std = 0.02;
    const projStd = std / Math.sqrt(2 * cfg.nLayer);
    this.wte = param(vocab, d, std, rand);       // token table (tied with the head)
    this.wpe = param(cfg.ctx, d, std, rand);     // position table
    this.layers = [];
    for (let i = 0; i < cfg.nLayer; i++) {
      this.layers.push({
        ln1g: constant(1, d, 1), ln1b: constant(1, d, 0),
        wq: param(d, d, std, rand), bq: constant(1, d, 0),
        wk: param(d, d, std, rand), bk: constant(1, d, 0),
        wv: param(d, d, std, rand), bv: constant(1, d, 0),
        wo: param(d, d, projStd, rand), bo: constant(1, d, 0),
        ln2g: constant(1, d, 1), ln2b: constant(1, d, 0),
        w1: param(d, d * cfg.mlpMult, std, rand), b1: constant(1, d * cfg.mlpMult, 0),
        w2: param(d * cfg.mlpMult, d, projStd, rand), b2: constant(1, d, 0),
      });
    }
    this.lnfg = constant(1, d, 1);
    this.lnfb = constant(1, d, 0);
  }

  get params() {
    const list = [this.wte, this.wpe, this.lnfg, this.lnfb];
    for (const L of this.layers) {
      list.push(L.ln1g, L.ln1b, L.wq, L.bq, L.wk, L.bk, L.wv, L.bv, L.wo, L.bo,
        L.ln2g, L.ln2b, L.w1, L.b1, L.w2, L.b2);
    }
    return list;
  }

  get paramCount() {
    return this.params.reduce((n, p) => n + p.data.length, 0);
  }

  // idx: array of token ids, length <= ctx. Returns logits [T, vocab] and, when
  // `collect` is set, the attention probabilities of the last block for the UI.
  forward(idx, collect = false) {
    const T = idx.length;
    if (T > this.cfg.ctx) throw new Error(`sequence ${T} longer than context ${this.cfg.ctx}`);
    const d = this.cfg.dModel;
    const tok = embed(this.wte, idx);
    const posIds = new Int32Array(T);
    for (let t = 0; t < T; t++) posIds[t] = t;
    const pos = embed(this.wpe, posIds);
    let x = add(tok, pos);
    const trace = [];
    for (let li = 0; li < this.layers.length; li++) {
      const L = this.layers[li];
      const h = layernorm(x, L.ln1g, L.ln1b);
      const q = addBias(matmul(h, L.wq), L.bq);
      const k = addBias(matmul(h, L.wk), L.bk);
      const v = addBias(matmul(h, L.wv), L.bv);
      const a = attention(q, k, v, this.cfg.nHead);
      x = add(x, addBias(matmul(a, L.wo), L.bo));
      const h2 = layernorm(x, L.ln2g, L.ln2b);
      const m = gelu(addBias(matmul(h2, L.w1), L.b1));
      x = add(x, addBias(matmul(m, L.w2), L.b2));
      if (collect && li === this.layers.length - 1) trace.push({ layer: li, attn: a });
    }
    const xf = layernorm(x, this.lnfg, this.lnfb);
    const logits = matmulT(xf, this.wte);
    return { logits, hidden: xf, trace, T, d };
  }

  loss(idx, targets) {
    const { logits } = this.forward(idx);
    return crossEntropy(logits, targets);
  }

  // Sample from the model one token at a time. `temp` 0 means greedy.
  generate(tok, prompt, { maxTokens = 220, temp = 0.9, topK = 40, onToken = null } = {}) {
    const ids = tok.encode(prompt).slice(-this.cfg.ctx);
    if (ids.length === 0) ids.push(0);
    const out = [];
    const rand = rng(0x9e3779b9 ^ ids.length);
    for (let step = 0; step < maxTokens; step++) {
      const ctxIds = ids.slice(-this.cfg.ctx);
      const { logits } = this.forward(ctxIds);
      const V = this.vocab;
      const last = (ctxIds.length - 1) * V;
      let next;
      if (temp <= 0.001) {
        let best = 0;
        for (let j = 1; j < V; j++) if (logits.data[last + j] > logits.data[last + best]) best = j;
        next = best;
      } else {
        const scored = [];
        for (let j = 0; j < V; j++) scored.push([j, logits.data[last + j]]);
        scored.sort((a, b) => b[1] - a[1]);
        const keep = scored.slice(0, Math.max(1, Math.min(topK, V)));
        const maxv = keep[0][1];
        let sum = 0;
        const probs = keep.map(([j, lv]) => {
          const p = Math.exp((lv - maxv) / temp);
          sum += p;
          return [j, p];
        });
        let r = rand() * sum;
        next = probs[probs.length - 1][0];
        for (const [j, p] of probs) {
          r -= p;
          if (r <= 0) { next = j; break; }
        }
      }
      ids.push(next);
      out.push(next);
      if (onToken) onToken(tok.words[next]);
    }
    return { ids: out, text: tok.decode(out) };
  }
}

export function makeBatch(data, cfg, batchSize, rand) {
  const idx = new Int32Array(batchSize * cfg.ctx);
  const targets = new Int32Array(batchSize * cfg.ctx);
  for (let b = 0; b < batchSize; b++) {
    const start = Math.floor(rand() * (data.length - cfg.ctx - 1));
    for (let t = 0; t < cfg.ctx; t++) {
      idx[b * cfg.ctx + t] = data[start + t];
      targets[b * cfg.ctx + t] = data[start + t + 1];
    }
  }
  return { idx, targets };
}

// Train for one step over a batch. Returns {loss, gradNorm}.
export function trainStep(model, data, cfg, batchSize, optimizer, seedRand) {
  const { idx, targets } = makeBatch(data, cfg, batchSize, seedRand);
  // A batch is flattened into one sequence of batchSize*ctx tokens by treating
  // each row as its own sequence: run them one row at a time and average.
  let total = 0;
  for (const p of model.params) p.grad.fill(0);
  let graph = 0;
  for (let b = 0; b < batchSize; b++) {
    const row = Array.from(idx.slice(b * cfg.ctx, (b + 1) * cfg.ctx));
    const tgt = targets.slice(b * cfg.ctx, (b + 1) * cfg.ctx);
    const { logits } = model.forward(row);
    const lossT = crossEntropy(logits, tgt);
    // scale so that the accumulated gradient is the batch mean
    lossT.grad[0] = 1 / batchSize;
    const topo = [];
    const seen = new Set();
    const visit = (t) => { if (seen.has(t)) return; seen.add(t); for (const p of t.parents) visit(p); topo.push(t); };
    visit(lossT);
    for (let i = topo.length - 1; i >= 0; i--) {
      const t = topo[i];
      if (t._backward) t._backward(t.grad);
    }
    graph += topo.length;
    total += lossT.data[0];
  }
  const gradNorm = optimizer.step(1.0);
  return { loss: total / batchSize, gradNorm, graph };
}

export { zeros, normal, rng, backward, Tensor, Adam };
