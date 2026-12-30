// Finite-difference check: every analytic gradient must match the numeric one.
import { CONFIGS, GPT, Tokenizer, vocabFrom, makeBatch } from '../src/model.js';
import { crossEntropy, useFloat64 } from '../src/tape.js';
useFloat64(true);

const text = 'the quick brown fox jumps over the lazy dog. '.repeat(4);
const tok = new Tokenizer(vocabFrom(text, 40));
const cfg = { ctx: 6, dModel: 8, nHead: 2, nLayer: 1, mlpMult: 2 };
const model = new GPT(tok.vocab, cfg, 7);
const data = tok.encode(text);
const idx = data.slice(0, cfg.ctx);
const targets = data.slice(1, cfg.ctx + 1);

const lossOf = () => model.loss(idx, targets).data[0];

// analytic
for (const p of model.params) p.grad.fill(0);
const lossT = model.loss(idx, targets);
const topo = [];
const seen = new Set();
(function visit(t) {
  if (seen.has(t)) return; seen.add(t);
  for (const q of t.parents) visit(q);
  topo.push(t);
})(lossT);
lossT.grad[0] = 1;
for (let i = topo.length - 1; i >= 0; i--) if (topo[i]._backward) topo[i]._backward(topo[i].grad);

const eps = 1e-5;
let worst = 0, worstName = '', checked = 0, failed = 0;
const params = model.params;
const names = ['wte','wpe','lnfg','lnfb'];
for (let pi = 0; pi < params.length; pi++) {
  const p = params[pi];
  const label = names[pi] || 'layer' + pi;
  for (let k = 0; k < p.data.length; k += 1) {
    const orig = p.data[k];
    p.data[k] = orig + eps;
    const up = lossOf();
    p.data[k] = orig - eps;
    const down = lossOf();
    p.data[k] = orig;
    const numeric = (up - down) / (2 * eps);
    const analytic = p.grad[k];
    const diff = Math.abs(numeric - analytic);
    checked++;
    if (diff > worst) { worst = diff; worstName = `${label}[${k}] num=${numeric.toExponential(3)} ana=${analytic.toExponential(3)}`; }
    if (diff > 1e-7) { failed++; if (failed < 8) console.log('MISMATCH', label, k, numeric, analytic, diff); }
  }
}
console.log(`checked ${checked} params, worst absolute error ${worst.toExponential(2)} at ${worstName}`);
console.log(`loss ${lossT.data[0].toFixed(4)}`);
if (failed > 0) { console.error(`${failed} gradients outside tolerance (1e-7 absolute)`); process.exit(1); }
console.log('gradcheck ok');
