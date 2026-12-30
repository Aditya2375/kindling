// Loads the shipped checkpoint and checks it generates, so a broken weight file fails CI.
import { readFileSync } from 'node:fs';
import { GPT, Tokenizer } from '../src/model.js';
import { paramsFromBuffer } from '../src/checkpoint.js';

const manifest = JSON.parse(readFileSync(new URL('../checkpoints/kindling.json', import.meta.url)));
const buf = new Float32Array(readFileSync(new URL('../checkpoints/kindling.bin', import.meta.url)).buffer.slice(0));
const tok = new Tokenizer(manifest.words);
const model = new GPT(tok.vocab, manifest.config, 1);
const filled = paramsFromBuffer(model, buf);
if (filled !== model.paramCount) throw new Error(`checkpoint holds ${filled}, model wants ${model.paramCount}`);

const { text, ids: out } = model.generate(tok, 'It is a truth', { maxTokens: 40, temp: 0.8, topK: 40 });
if (out.length !== 40) throw new Error('sampler returned the wrong number of tokens');
if (!/[A-Za-z]/.test(text)) throw new Error('sample contains no letters');
const ids = tok.encode('the quick brown fox');
const loss = model.loss(ids.slice(0, -1), ids.slice(1)).data[0];
if (!(loss > 0 && loss < 6)) throw new Error(`loss out of range: ${loss}`);
console.log(`checkpoint step ${manifest.step}, loss ${Number(manifest.loss).toFixed(3)}, sample ${JSON.stringify(text.slice(0, 40))}`);
console.log('smoke ok');
