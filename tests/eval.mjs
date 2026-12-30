// Full-pass loss on the training corpus: one forward per context window, no gradients.
import { CONFIGS, GPT, Tokenizer } from '../src/model.js';
import { readFileSync } from 'node:fs';
const text = readFileSync(new URL('../data/corpus.txt', import.meta.url), 'utf8');
const manifest = JSON.parse(readFileSync(new URL('../checkpoints/kindling.json', import.meta.url), 'utf8'));
const tok = new Tokenizer(manifest.words);
const data = tok.encode(text);
const cfg = CONFIGS[process.argv[2] || 'small'];
const model = new GPT(tok.vocab, cfg, 42);
const buf = readFileSync((process.argv[3] || new URL('../checkpoints/kindling.bin', import.meta.url)));
const w = new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
let off = 0;
for (const p of model.params) { p.data.set(w.subarray(off, off + p.data.length)); off += p.data.length; }
if (off !== w.length) throw new Error(`weights ${w.length} did not match params ${off}`);
const ctx = cfg.ctx;
let total = 0, n = 0;
for (let s = 0; s + ctx + 1 <= data.length; s += ctx) {
  const row = data.slice(s, s + ctx);
  const tgt = data.slice(s + 1, s + ctx + 1);
  total += model.loss(row, tgt).data[0];
  n++;
}
console.log('eval loss', (total / n).toFixed(4), 'windows', n, 'perplexity', Math.exp(total / n).toFixed(2), 'tokens', data.length);
