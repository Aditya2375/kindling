import { CONFIGS, GPT, Tokenizer, trainStep } from '../src/model.js';
import { Adam, rng } from '../src/tape.js';
import { readFileSync } from 'node:fs';
const text = readFileSync(new URL('../data/corpus.txt', import.meta.url), 'utf8');
const tok = new Tokenizer(text);
const data = tok.encode(text);
const name = process.argv[2] || 'small';
const cfg = CONFIGS[name];
const model = new GPT(tok.vocab, cfg, 42);
const opt = new Adam(model.params, { lr: 3e-3 });
console.log(name, 'params', model.paramCount, 'vocab', tok.vocab, 'tokens', data.length);
const rand = rng(1);
let t0 = performance.now();
for (let i = 0; i < 5; i++) {
  const { loss } = trainStep(model, data, cfg, 4, opt, rand);
  const dt = (performance.now() - t0) / 1000; t0 = performance.now();
  console.log('step', i, 'loss', loss.toFixed(4), 'ms', (dt * 1000).toFixed(0));
}
