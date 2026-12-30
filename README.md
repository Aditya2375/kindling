# kindling

A word-level GPT that trains in the browser tab. No framework, no API key, no server, no build
step. The forward pass, the backward pass, Adam and the sampler are all in this repo as plain
JavaScript you can read in an afternoon.

**Live:** https://aditya2375.github.io/kindling/

- 1,115,392 parameters, 3 blocks, 4 heads of 32 channels, context 64 tokens
- 4,001-word vocabulary, 4,051,942 characters of public-domain prose (six novels by Jane Austen)
- **1.238 bits per character** on held-out text, against 1.83 for the character-level build it replaced
- Ships with trained weights; a visitor can also start a fresh run and watch the loss fall
- Every analytic gradient is checked against a numeric one in float64 (`1.1e-8` worst error)

## Why the model moved from characters to words

The first build was character-level: 135,864 parameters, an 83-character vocabulary, 75,876
characters of *Pride and Prejudice*, 15,000 steps. It learned spelling, punctuation and the names
of the novel, and its samples read like `of Mr. Spooulht one," said Mr. Bennet, indeed the twice`.
The loop was not broken — its gradients were verified to 1e-8 — but one CPU core gives about 1,400
tokens a second, and a character-level model needs tens of millions of tokens before it can hold a
sentence together. It was a compute wall, not a setting.

Words buy grammar per step instead of spelling. A 64-token context now covers whole sentences, the
vocabulary carries Austen's actual words, and the same core produces prose in about twenty minutes
of training. The old build is still in this repository's history if you want to read it, and its
weights measure **1.83 bits per character** on the same kind of held-out text, which is the honest
comparison: the word-level model is at **1.238**.

Bits per character rather than per-token loss, because per-token loss is not comparable across
tokenizers and would flatter the new model by construction.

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
| `src/model.js` | the transformer: embeddings, blocks, attention, tied head, sampler, tokenizer |
| `src/worker.js` | owns the weights; runs training and sampling off the main thread |
| `src/app.js` | draws the loss curve, the attention grid and the next-token distribution |
| `src/checkpoint.js` | one flat float32 blob in parameter order, plus a JSON manifest |
| `tests/gradcheck.mjs` | finite-difference check of every parameter |
| `tests/smoke.mjs` | loads the shipped weights and samples, so a broken file fails CI |
| `tests/eval.mjs` | recomputes the loss over the corpus from the shipped weights |
| `train.py` | the numpy trainer that produced the shipped weights (see below) |
| `data/corpus.txt` | 4,051,942 characters: six Austen novels, Project Gutenberg |

## How one forward pass works

Tokens are words and punctuation. `encode("It is")` gives two integers. Everything after that is
matrix arithmetic on a `Float32Array`.

1. **Embed.** `wte[id] + wpe[position]` gives a `T × 128` matrix. Both tables are learned.
2. **Block, three times.**
   - Layer norm, then three linear projections `Wq`, `Wk`, `Wv` (each `128 × 128`).
   - Scaled dot product per head: `scores = QKᵀ / √32`, masked so position `t` cannot see
     `> t`, softmaxed, multiplied by `V`. Four heads, so four separate 32-wide subspaces.
   - Output projection and a residual add.
   - Layer norm, up to `512` wide, GELU, back down to `128`, residual add.
3. **Head.** Final layer norm, then `hidden × wteᵀ` — the output head shares weights with the
   token table, which is what GPT-2 does and saves 512,128 parameters (4,001 × 128).
4. **Loss.** Cross entropy against the next word at every position. The average over the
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
loss 2.3287
gradcheck ok
```

Run it with `node tests/gradcheck.mjs`. CI runs it and the smoke test on every push.

## Reproducing the shipped weights

Training ran in numpy, because BLAS on one core is roughly ten times faster than the JavaScript
tape, and the point of the browser build is inference. `train.py` is the harness: it builds the
vocabulary, holds out the last 5% of each novel, trains, and checkpoints.

```bash
python3 train.py --steps 40000 --seconds 300 --resume ckpt --out ckpt   # trains, resumable
python3 train.py --eval --resume ckpt                                   # held-out measurement
```

7,406 steps, batch 16, context 64, Adam with warmup and cosine decay, about 4,500 tokens per
second on one core. Every gradient in the numpy path is checked against finite differences in
float64 before a long run (`--gradcheck`, worst relative error 1.06e-05).

Held-out measurement (the last 5% of each novel, never trained on, 44,285 tokens):

| measure | value |
| --- | --- |
| validation loss | 4.2104 nats per token |
| perplexity | 67.38 |
| characters per token | 4.907 |
| **bits per character** | **1.238** |

The character-level build, on its own corpus, measured 1.2706 nats per character, which is 1.83
bits per character. Different corpora, same measure, so the comparison is fair in the way that
matters: how many bits the model needs to predict the next character of English prose.

## Limits, stated plainly

- It writes sentences, not sense. At 1.24 bits per character the grammar is Austen's and the
  meaning drifts within a clause or two; it does not know facts and cannot answer questions.
- The vocabulary is 4,001 words, so about 3% of tokens are `<unk>`. Rare names and archaisms go
  missing, and you can see it in the samples.
- Held out text is 5% of each novel, so the validation number is a fair sample of the same
  author, not of English in general.
- Generation re-runs the whole context each step (no KV cache). At this size that is fast enough
  to stream and much easier to read.
- Training in the tab uses one thread and is slow; it is there so the loop is visible, not so it
  is practical. The shipped weights came from `train.py`.

## If someone asks how it was built

- **Why from scratch?** Because "I used a library" and "I wrote the backward pass" are different
  claims, and only the second one is interesting to talk about.
- **How do you know it is right?** Finite differences on every parameter, in float64, in CI, on
  both the JavaScript and the numpy paths. A model that trains is not proof; a gradient that
  matches to 1e-8 is.
- **Why did it change from characters to words?** Because the character-level model could not form
  sentences on one core, and I would rather ship output that reads. The old build is in the
  history and its number is in this README for comparison.
- **Where does the compute come from?** One CPU core, both for the shipped weights and for the
  visitor's own run. The site is static files on GitHub Pages; the download is a 4.5 MB weight
  file.
- **Why a worker?** Training blocks a thread for hundreds of milliseconds per step. In a worker,
  the page keeps painting and the stop button still works.
- **What would you do next?** KV cache for generation, a larger vocabulary with subword units so
  `<unk>` disappears, more passes over more text, and a held-out split across authors so the
  number says something about English rather than about Austen.

## Licence

MIT. Corpus is public domain, from Project Gutenberg.
