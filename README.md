# kindling

A character-level GPT that trains in the browser tab. No framework, no API key, no server, no
build step. The forward pass, the backward pass, Adam and the sampler are all in this repo as
plain JavaScript you can read in an afternoon.

**Live:** https://aditya2375.github.io/kindling/

- 135,864 parameters, 2 blocks, 4 heads of 18 channels, context 48
- 83-character vocabulary, 75,876 characters of public-domain prose (the opening chapters of *Pride and Prejudice*)
- Ships with a trained checkpoint; a visitor can also start a fresh run and watch the loss fall
- Every analytic gradient is checked against a numeric one in float64 (`1.1e-8` worst error)

## Run it

```bash
git clone https://github.com/Aditya2375/kindling
cd kindling
python3 -m http.server 8000
# open http://localhost:8000
```

There is nothing to install. It has to be served over HTTP rather than opened as a file,
because the page uses a module worker and `fetch`.

## The pieces

| file | what it does |
| --- | --- |
| `src/tape.js` | tensors, nine ops, each with its own derivative, plus Adam |
| `src/model.js` | the transformer: embeddings, blocks, attention, tied head, sampler |
| `src/worker.js` | owns the weights; runs training and sampling off the main thread |
| `src/app.js` | draws the loss curve, the attention grid and the next-character distribution |
| `src/checkpoint.js` | one flat float32 blob in parameter order, plus a JSON manifest |
| `tests/gradcheck.mjs` | finite-difference check of every parameter |
| `tests/train.mjs` | the script that produced the shipped weights |
| `data/corpus.txt` | 75,876 characters: the opening chapters of *Pride and Prejudice* |

## How one forward pass works

Tokens are characters. `encode("It is")` gives four integers. Everything after that is
matrix arithmetic on a `Float32Array`.

1. **Embed.** `wte[id] + wpe[position]` gives a `T × 72` matrix. Both tables are learned.
2. **Block, twice.**
   - Layer norm, then three linear projections `Wq`, `Wk`, `Wv` (each `72 × 72`).
   - Scaled dot product per head: `scores = QKᵀ / √18`, masked so position `t` cannot see
     `> t`, softmaxed, multiplied by `V`. Four heads, so four separate 18-wide subspaces.
   - Output projection and a residual add.
   - Layer norm, up to `288` wide, GELU, back down to `72`, residual add.
3. **Head.** Final layer norm, then `hidden × wteᵀ` — the output head shares weights with the
   token table, which is what GPT-2 does and saves 5,976 parameters (83 × 72).
4. **Loss.** Cross entropy against the next character at every position. The average over the
   sequence is the number on the chart.

Backward is the same list in reverse. Each op's `_backward(grad)` writes into its inputs'
`.grad`, so the chain rule is expressed as accumulation. `matmul` needs two gradients
(`dA = g·Bᵀ`, `dB = Aᵀ·g`); layer norm needs the three-term form with the mean of the incoming
gradient and the mean of its product with the normalised input; softmax inside attention needs
`P ⊙ (dP − Σ dP·P)` per row.

Adam keeps a first and second moment per parameter, applies bias correction, and clips the
global gradient norm to 1.0 before the update.

## Why you can trust the gradients

A hand-written backward pass is exactly where silent bugs live: a wrong `1/√d` or a missing
transpose still trains, just worse. `tests/gradcheck.mjs` compares every analytic gradient to
`(L(w+ε) − L(w−ε)) / 2ε` computed in float64, and fails the build above `1e-7` absolute error.

```
checked 888 params, worst absolute error 1.12e-8
gradcheck ok
```

Run it with `node tests/gradcheck.mjs`. CI runs it on every push.

## Reproducing the shipped weights

```bash
node tests/train.mjs 15000 small checkpoints/kindling.bin
```

15,000 steps, batch 4, Adam with a linear warmup and cosine decay: about an hour of one laptop core,
spread over runs that resume from the checkpoint. The script writes a checkpoint every 200 steps and
prints a sample so you can watch it go from noise to words to phrases.

Full-pass loss over all 1,580 context windows is **1.2706** (perplexity 3.56). `node tests/eval.mjs small`
recomputes it from the shipped weights, one forward pass per window, so it carries no sampling noise.

Two numbers drove the shape of this: tokens per second and passes over the text. A character-level
model learns nothing until it has seen the corpus many times, and one browser-sized core manages
about 1,400 tokens per second with the small model. So the shipped model is the small one (136k
parameters, context 48) and the corpus is 75,880 characters, which puts thirty-eight passes inside an
hour. The medium model (350k parameters, context 64) is still selectable in the page: it learns
better per token and worse per minute, which is the trade a laptop makes.

A larger corpus was the first thing I tried, and it stalled at loss 2.6, which is bigram level: one
hour over 310,000 characters is fewer than two passes. That is not a bug in the loop, it is the
compute budget being smaller than the data.

## Limits, stated plainly

- 136k parameters learns spelling, punctuation, names and the shape of a clause. It does not write
  sentences yet, does not know facts and cannot answer questions. Loss is still falling, about 0.01
  per thousand steps at 15k, so what is left is compute: more passes over more text, not a setting.
- Character level, so it is slow per word compared with a BPE tokenizer.
- Generation re-runs the whole context each step (no KV cache). At this size that is ~40 ms per
  character, which is fast enough to stream and much easier to read.
- Training in the tab uses one thread. `small` exists for laptops that cannot spare a core.

## If someone asks how it was built

- **Why from scratch?** Because "I used a library" and "I wrote the backward pass" are
  different claims, and only the second one is interesting to talk about.
- **How do you know it is right?** Finite differences on every parameter, in float64, in CI.
  A model that trains is not proof; a gradient that matches to 1e-8 is.
- **Where does the compute come from?** The visitor's CPU. The site is static files on GitHub
  Pages; the only download is a 1.4 MB weight file.
- **Why a worker?** Training blocks a thread for ~500 ms per step. In a worker, the page keeps
  painting and the stop button still works.
- **What would you do next?** KV cache for generation, BPE tokens, more passes over more text,
  and a held-out split so the reported loss is not just training loss.

## Licence

MIT. Corpus is public domain, from Project Gutenberg.
