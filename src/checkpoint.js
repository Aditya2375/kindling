// Checkpoints are one flat float32 blob in parameter order, plus a JSON manifest
// holding the model config and the tokenizer alphabet.

export function paramsToBuffer(model) {
  const params = model.params;
  const total = params.reduce((n, p) => n + p.data.length, 0);
  const buf = new Float32Array(total);
  let off = 0;
  for (const p of params) { buf.set(p.data, off); off += p.data.length; }
  return buf;
}

export function paramsFromBuffer(model, buf) {
  const params = model.params;
  let off = 0;
  for (const p of params) {
    if (off + p.data.length > buf.length) throw new Error('checkpoint shorter than model');
    p.data.set(buf.subarray(off, off + p.data.length));
    off += p.data.length;
  }
  return off;
}

export function manifestFor(model, tok, extra = {}) {
  return {
    config: model.cfg,
    vocab: model.vocab,
    chars: tok.chars,
    params: model.paramCount,
    ...extra,
  };
}
