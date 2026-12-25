// Train a checkpoint. Usage: node tests/train.mjs [steps] [config] [out]
import { writeFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { CONFIGS, GPT, Tokenizer, trainStep } from '../src/model.js';
import { Adam, rng } from '../src/tape.js';
import { paramsToBuffer, manifestFor } from '../src/checkpoint.js';
import { readFileSync } from 'node:fs';

const steps = Number(process.argv[2] || 6000);
const cfgName = process.argv[3] || 'medium';
const out = process.argv[4] || 'checkpoints/kindling.bin';
const resume = process.argv[5] || null;
const text = readFileSync(new URL('../data/corpus.txt', import.meta.url), 'utf8');
const tok = new Tokenizer(text);
const data = tok.encode(text);
const cfg = CONFIGS[cfgName];
const model = new GPT(tok.vocab, cfg, 20261225);
let priorSteps = 0;
if (resume) {
  const { paramsFromBuffer } = await import('../src/checkpoint.js');
  const buf = new Float32Array(readFileSync(resume).buffer.slice(0));
  console.log('resumed', paramsFromBuffer(model, buf), 'weights from', resume);
  try {
    const man = JSON.parse(readFileSync(out.replace(/\.bin$/, '.json'), 'utf8'));
    priorSteps = man.step || 0;
    console.log('continuing from step', priorSteps);
  } catch { /* first run */ }
}
const peakLr = Number(process.env.PEAK_LR || 1e-3);
const warmup = 200;
const opt = new Adam(model.params, { lr: peakLr, weightDecay: Number(process.env.WD || 0.01) });
const rand = rng(99);
let best = Infinity;
const t0 = Date.now();
let running = [];
for (let step = 1; step <= steps; step++) {
  // linear warmup then cosine decay: a flat 3e-3 plateaus around loss 2.6
  const progress = step / steps;
  opt.lr = process.env.CHUNK === '1' ? peakLr * (0.05 + 0.95 * (1 - progress)) : (step < warmup ? peakLr * (step / warmup) : peakLr * (0.05 + 0.95 * 0.5 * (1 + Math.cos(Math.PI * progress))));
  const { loss } = trainStep(model, data, cfg, Number(process.env.BATCH || 4), opt, rand);
  running.push(loss);
  if (running.length > 50) running.shift();
  if (step % 50 === 0 || step === 1) {
    const avg = running.reduce((a, b) => a + b, 0) / running.length;
    const secs = (Date.now() - t0) / 1000;
    console.log(`step ${priorSteps + step} loss ${avg.toFixed(4)} lr ${opt.lr.toExponential(1)} ${(secs / step * 1000).toFixed(0)}ms/step`);
    if (avg < best) best = avg;
  }
  if (step % 200 === 0 || step === steps) {
    mkdirSync(dirname(out), { recursive: true });
    writeFileSync(out, Buffer.from(paramsToBuffer(model).buffer));
    if (step % 400 === 0 || step === steps) {
      const sample = model.generate(tok, 'It is a truth', { maxTokens: 160, temp: 0.8, topK: 40 });
      console.log('sample:', JSON.stringify(sample.text.slice(0, 220)));
    }
    writeFileSync(out.replace(/\.bin$/, '.json'), JSON.stringify(manifestFor(model, tok, { step: priorSteps + step, loss: running.reduce((a, b) => a + b, 0) / running.length, best, corpusChars: data.length })));
  }
}
console.log('done', ((Date.now() - t0) / 1000).toFixed(0), 's');
