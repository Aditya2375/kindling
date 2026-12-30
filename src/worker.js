// The worker owns the weights so the page stays at 60fps while it trains.
// Messages in: init, generate, train, stop, attention.
// Messages out: ready, token, gen-done, step, sample, train-done, attn, error.

import { CONFIGS, GPT, Tokenizer, vocabFrom, trainStep } from './model.js';
import { Adam, rng } from './tape.js';
import { paramsFromBuffer } from './checkpoint.js';

const CHECKPOINT = new URL('../checkpoints/kindling.bin', import.meta.url);
const MANIFEST = new URL('../checkpoints/kindling.json', import.meta.url);

let model = null;
let tok = null;
let data = null;
let config = null;
let training = false;
let stopFlag = false;

const post = (msg, transfer) => self.postMessage(msg, transfer || []);

async function loadCheckpoint() {
  const [manifestRes, binRes] = await Promise.all([fetch(MANIFEST), fetch(CHECKPOINT)]);
  if (!manifestRes.ok || !binRes.ok) throw new Error('checkpoint missing');
  const manifest = await manifestRes.json();
  const buf = new Float32Array(await binRes.arrayBuffer());
  tok = new Tokenizer(manifest.words);
  config = manifest.config;
  const m = new GPT(tok.vocab, config, 1);
  const filled = paramsFromBuffer(m, buf);
  if (filled !== m.paramCount) throw new Error(`checkpoint has ${filled} weights, model wants ${m.paramCount}`);
  return { model: m, manifest };
}

async function ensureCorpus() {
  if (data) return data;
  const res = await fetch(new URL('../data/corpus.txt', import.meta.url));
  const text = await res.text();
  if (!tok) tok = new Tokenizer(vocabFrom(text));
  data = tok.encode(text);
  return data;
}

async function handleInit() {
  try {
    const { model: m, manifest } = await loadCheckpoint();
    model = m;
    post({
      type: 'ready',
      params: model.paramCount,
      vocab: tok.vocab,
      config,
      trainedStep: manifest.step || 0,
      trainedLoss: manifest.loss || null,
      trainedChars: manifest.corpusChars || null,
      source: 'checkpoint',
    });
  } catch (err) {
    // No checkpoint: start from a fresh model so training still works offline.
    const corpus = await ensureCorpus();
    config = CONFIGS.medium;
    model = new GPT(tok.vocab, config, 7);
    post({ type: 'ready', params: model.paramCount, vocab: tok.vocab, config, source: 'scratch', error: String(err.message || err) });
  }
}

function handleGenerate({ prompt, temp, topK, max, target }) {
  if (!model) return;
  const t0 = performance.now();
  let count = 0;
  let prev = '';
  let tight = false;
  const { text } = model.generate(tok, prompt, {
    maxTokens: max,
    temp,
    topK,
    onToken: (word) => {
      count++;
      // The page streams token by token, so the spacing rules the decoder
      // applies have to travel with each token.
      const closing = /^[.,;:!?"\u201d\u2019\u2014\u2013-]$/.test(word);
      const opening = /^[\u201c\u2018(]$/.test(word);
      let piece;
      if (word === '\n\n') piece = word;
      else if (closing) piece = word;
      else if (opening) piece = (prev === '' || prev === '\n\n' ? '' : ' ') + word;
      else piece = (tight || prev === '' || prev === '\n\n' ? '' : ' ') + word;
      tight = opening;
      prev = word;
      post({ type: 'token', ch: piece, target });
    },
  });
  post({ type: 'gen-done', ms: performance.now() - t0, tokens: count, text, target });
}

async function handleTrain({ cfgName, steps, batch, lr }) {
  if (training) return;
  training = true;
  stopFlag = false;
  try {
    await ensureCorpus();
    const cfg = CONFIGS[cfgName] || CONFIGS.medium;
    config = cfg;
    model = new GPT(tok.vocab, cfg, Date.now() & 0xffff);
    const opt = new Adam(model.params, { lr: lr || 3e-3, weightDecay: 0.01 });
    const rand = rng(Date.now() & 0x7fffffff);
    post({ type: 'train-start', params: model.paramCount, config: cfg, tokens: data.length });
    const t0 = performance.now();
    for (let step = 1; step <= steps && !stopFlag; step++) {
      const { loss } = trainStep(model, data, cfg, batch, opt, rand);
      const elapsed = performance.now() - t0;
      post({ type: 'step', step, loss, msPerStep: elapsed / step });
      if (step % 100 === 0 || step === steps) {
        const sample = model.generate(tok, 'It is a truth', { maxTokens: 90, temp: 0.8, topK: 40 });
        post({ type: 'sample', step, text: sample.text });
      }
      // yield so stop messages and UI updates get through
      await new Promise((r) => setTimeout(r, 0));
    }
    post({ type: 'train-done', steps: stopFlag ? 'stopped' : steps });
  } catch (err) {
    post({ type: 'error', message: String(err && err.stack || err) });
  } finally {
    training = false;
  }
}

function handleAttention({ text, layer, head }) {
  try { attentionInner({ text, layer, head }); } catch (err) { post({ type: 'error', message: 'attention: ' + (err && err.stack || err) }); }
}

function attentionInner({ text, layer, head }) {
  if (!model) return;
  const ids = tok.encode(text).slice(-config.ctx);
  if (ids.length < 2) return;
  const { logits, trace } = model.forward(ids, true);
  const attn = trace[trace.length - 1].attn;
  const T = ids.length;
  // every head's weights, not just head 0: the page's head selector indexes into this
  const probs = attn.probs;
  // top predictions for the next token, from the last position
  const V = tok.vocab;
  const last = (T - 1) * V;
  const order = [];
  for (let j = 0; j < V; j++) order.push([j, logits.data[last + j]]);
  order.sort((a, b) => b[1] - a[1]);
  let sum = 0;
  for (const [, v] of order) sum += Math.exp(v - order[0][1]);
  const next = order.slice(0, 8).map(([j, v]) => ({ ch: tok.words[j], p: Math.exp(v - order[0][1]) / sum }));
  post({
    type: 'attn',
    T,
    nHead: config.nHead,
    headDim: config.dModel / config.nHead,
    probs,
    tokens: ids.map((i) => tok.words[i]),
    next,
    head: head || 0,
    layer: layer || 0,
  }, [probs.buffer]);
}

self.onmessage = (ev) => {
  const msg = ev.data || {};
  if (msg.type === 'init') handleInit();
  else if (msg.type === 'generate') handleGenerate(msg);
  else if (msg.type === 'train') handleTrain(msg);
  else if (msg.type === 'stop') { stopFlag = true; }
  else if (msg.type === 'attention') handleAttention(msg);
};
