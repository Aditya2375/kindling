"""Train kindling's model with numpy: a pre-LN transformer, word-level tokens.

The browser runs the same architecture in JavaScript (src/model.js). This script
is the training harness: it writes a flat float32 weight file plus a JSON
manifest the page loads, in the same parameter order the JS model expects.

  python3 train.py --steps 4000 --out /workspace/kindling-work/ckpt

Every gradient here is written by hand and checked against finite differences
with --gradcheck before a long run.
"""
import argparse, json, math, os, re, sys, time
import numpy as np

# ---------------------------------------------------------------- corpus

TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.,;:!?\"“”‘’—–-]|\n\n")


def load_corpus(paths):
    parts = []
    for f in sorted(paths):
        t = open(f, encoding="utf-8", errors="replace").read()
        s = t.find("*** START OF")
        if s != -1:
            t = t[t.find("\n", s) + 1:]
        e = t.find("*** END OF")
        if e != -1:
            t = t[:e]
        t = t.replace("\r", "")
        t = re.sub(r"\[Illustration[^\]]*\]", " ", t, flags=re.S)
        t = re.sub(r"_([^_\n]{1,80})_", r"\1", t)
        # Curly apostrophes were splitting every possessive into three tokens
        # ("Wentworth", "’", "s"), which cost context and produced "Wentworth’ s".
        t = t.replace("\u2019", "'")
        parts.append(t)
    return "\n\n".join(parts)


def build_vocab(tokens, size):
    from collections import Counter
    c = Counter(tokens)
    words = [w for w, _ in c.most_common(size)]
    stoi = {w: i for i, w in enumerate(words)}
    return words, stoi


# ---------------------------------------------------------------- model

def layernorm_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    d = x - mu
    var = (d * d).mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xh = d * rstd
    return xh * g + b, (xh, rstd, g)


def layernorm_bwd(dy, cache):
    xh, rstd, g = cache
    n = xh.shape[-1]
    dxh = dy * g
    return (rstd / n) * (n * dxh - dxh.sum(-1, keepdims=True)
                         - xh * (dxh * xh).sum(-1, keepdims=True)), \
           (dy * xh).reshape(-1, n).sum(0), dy.reshape(-1, n).sum(0)


def gelu_fwd(x):
    c = math.sqrt(2.0 / math.pi)
    u = c * (x + 0.044715 * x ** 3)
    t = np.tanh(u)
    return 0.5 * x * (1 + t), (x, t)


def gelu_bwd(dy, cache):
    x, t = cache
    c = math.sqrt(2.0 / math.pi)
    du = c * (1 + 3 * 0.044715 * x * x)
    return dy * (0.5 * (1 + t) + 0.5 * x * (1 - t * t) * du)


def softmax(x):
    m = x.max(-1, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(-1, keepdims=True)


class Model:
    def __init__(self, vocab, cfg, seed=1, dtype=np.float32):
        self.cfg = cfg
        self.dt = dtype
        rng = np.random.default_rng(seed)
        d, L, V = cfg["d"], cfg["layers"], vocab
        f = cfg["mlp"] * d
        std, pstd = 0.02, 0.02 / math.sqrt(2 * L)
        P = {}
        P["wte"] = rng.normal(0, std, (V, d)).astype(self.dt)
        P["wpe"] = rng.normal(0, std, (cfg["ctx"], d)).astype(self.dt)
        for i in range(L):
            P[f"l{i}.ln1g"] = np.ones(d, self.dt); P[f"l{i}.ln1b"] = np.zeros(d, self.dt)
            P[f"l{i}.wq"] = rng.normal(0, std, (d, d)).astype(self.dt)
            P[f"l{i}.wk"] = rng.normal(0, std, (d, d)).astype(self.dt)
            P[f"l{i}.wv"] = rng.normal(0, std, (d, d)).astype(self.dt)
            P[f"l{i}.bq"] = np.zeros(d, self.dt); P[f"l{i}.bk"] = np.zeros(d, self.dt)
            P[f"l{i}.bv"] = np.zeros(d, self.dt)
            P[f"l{i}.wo"] = rng.normal(0, pstd, (d, d)).astype(self.dt)
            P[f"l{i}.bo"] = np.zeros(d, self.dt)
            P[f"l{i}.ln2g"] = np.ones(d, self.dt); P[f"l{i}.ln2b"] = np.zeros(d, self.dt)
            P[f"l{i}.w1"] = rng.normal(0, std, (d, f)).astype(self.dt)
            P[f"l{i}.b1"] = np.zeros(f, self.dt)
            P[f"l{i}.w2"] = rng.normal(0, pstd, (f, d)).astype(self.dt)
            P[f"l{i}.b2"] = np.zeros(d, self.dt)
        P["lnfg"] = np.ones(d, self.dt); P["lnfb"] = np.zeros(d, self.dt)
        self.P = P
        self.no_decay = {k for k in P if k.endswith(("g", "b")) or k.endswith(("ln1g", "ln1b", "ln2g", "ln2b", "lnfg", "lnfb"))}

    def param_count(self):
        return int(sum(v.size for v in self.P.values()))

    def forward(self, idx, targets=None):
        P, cfg = self.P, self.cfg
        B, T = idx.shape
        d, H = cfg["d"], cfg["heads"]
        hd = d // H
        x = P["wte"][idx] + P["wpe"][:T][None, :, :]
        cache = []
        mask = np.tril(np.ones((T, T), self.dt))
        for i in range(cfg["layers"]):
            h, ln1 = layernorm_fwd(x, P[f"l{i}.ln1g"], P[f"l{i}.ln1b"])
            q = h @ P[f"l{i}.wq"] + P[f"l{i}.bq"]
            k = h @ P[f"l{i}.wk"] + P[f"l{i}.bk"]
            v = h @ P[f"l{i}.wv"] + P[f"l{i}.bv"]
            qh = q.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            kh = k.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            vh = v.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            att = (qh @ kh.transpose(0, 1, 3, 2)) / math.sqrt(hd)
            att = np.where(mask[None, None] > 0, att, -1e30)
            probs = softmax(att)
            out = (probs @ vh).transpose(0, 2, 1, 3).reshape(B, T, d)
            x = x + out @ P[f"l{i}.wo"] + P[f"l{i}.bo"]
            h2, ln2 = layernorm_fwd(x, P[f"l{i}.ln2g"], P[f"l{i}.ln2b"])
            m, gl = gelu_fwd(h2 @ P[f"l{i}.w1"] + P[f"l{i}.b1"])
            x = x + m @ P[f"l{i}.w2"] + P[f"l{i}.b2"]
            cache.append((ln1, h, qh, kh, vh, probs, out, ln2, h2, gl, m))
        xf, lnf = layernorm_fwd(x, P["lnfg"], P["lnfb"])
        logits = xf @ P["wte"].T
        if targets is None:
            return logits, None
        logits = logits - logits.max(-1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(-1, keepdims=True)
        n = B * T
        loss = -np.log(np.maximum(probs.reshape(-1, probs.shape[-1])[np.arange(n), targets.reshape(-1)], 1e-12)).mean()
        return logits, (probs, xf, lnf, cache, loss, idx, targets, B, T)

    def backward(self, dlogits, state):
        P, cfg = self.P, self.cfg
        probs, xf, lnf, cache, loss, idx, targets, B, T = state
        d, H = cfg["d"], cfg["heads"]
        hd = d // H
        G = {}
        n = B * T
        dl = probs.copy().reshape(n, -1)
        dl[np.arange(n), targets.reshape(-1)] -= 1
        dl = (dl / n).reshape(B, T, -1)
        G["wte"] = dl.reshape(n, -1).T @ xf.reshape(n, d)
        dxf = dl @ P["wte"]
        dx, dlnfg, dlnfb = layernorm_bwd(dxf, lnf)
        G["lnfg"], G["lnfb"] = dlnfg, dlnfb
        for i in reversed(range(cfg["layers"])):
            ln1, h, qh, kh, vh, att, out, ln2, h2, gl, m = cache[i]
            # The block is x2 = x1 + mlp(ln2(x1)) and x1 = x0 + attn(ln1(x0)),
            # so the mlp comes first in reverse, then its gradient joins the
            # residual before the attention path sees it.
            dm = dx @ P[f"l{i}.w2"].T
            G[f"l{i}.w2"] = m.reshape(n, -1).T @ dx.reshape(n, d)
            G[f"l{i}.b2"] = dx.sum((0, 1))
            dpre = gelu_bwd(dm, gl)
            G[f"l{i}.w1"] = h2.reshape(n, d).T @ dpre.reshape(n, -1)
            G[f"l{i}.b1"] = dpre.sum((0, 1))
            dh2 = dpre @ P[f"l{i}.w1"].T
            dln2, dg2, db2 = layernorm_bwd(dh2.reshape(B, T, d), ln2)
            G[f"l{i}.ln2g"], G[f"l{i}.ln2b"] = dg2, db2
            dx1 = dx + dln2
            # attention path
            G[f"l{i}.bo"] = dx1.sum((0, 1))
            G[f"l{i}.wo"] = out.reshape(n, d).T @ dx1.reshape(n, d)
            dout = (dx1 @ P[f"l{i}.wo"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            dprobs = dout @ vh.transpose(0, 1, 3, 2)
            dvh = att.transpose(0, 1, 3, 2) @ dout
            datt = att * (dprobs - (dprobs * att).sum(-1, keepdims=True))
            dqh = (datt @ kh) / math.sqrt(hd)
            dkh = (datt.transpose(0, 1, 3, 2) @ qh) / math.sqrt(hd)
            dq = dqh.transpose(0, 2, 1, 3).reshape(n, d)
            dk = dkh.transpose(0, 2, 1, 3).reshape(n, d)
            dv = dvh.transpose(0, 2, 1, 3).reshape(n, d)
            hn = h.reshape(n, d)
            G[f"l{i}.wq"] = hn.T @ dq; G[f"l{i}.bq"] = dq.sum(0)
            G[f"l{i}.wk"] = hn.T @ dk; G[f"l{i}.bk"] = dk.sum(0)
            G[f"l{i}.wv"] = hn.T @ dv; G[f"l{i}.bv"] = dv.sum(0)
            dh = dq @ P[f"l{i}.wq"].T + dk @ P[f"l{i}.wk"].T + dv @ P[f"l{i}.wv"].T
            dln1, dg, db = layernorm_bwd(dh.reshape(B, T, d), ln1)
            G[f"l{i}.ln1g"], G[f"l{i}.ln1b"] = dg, db
            dx = dx1 + dln1
        dwte = np.zeros_like(P["wte"])
        np.add.at(dwte, idx.reshape(-1), dx.reshape(n, d))
        G["wte"] = G["wte"] + dwte
        dwpe = np.zeros_like(P["wpe"])
        np.add.at(dwpe, np.arange(T)[None, :].repeat(B, 0).reshape(-1), dx.reshape(n, d))
        G["wpe"] = dwpe
        return G, loss


class Adam:
    def __init__(self, params, lr=3e-4, b1=0.9, b2=0.95, eps=1e-8, wd=0.1, no_decay=()):
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0; self.lr = lr; self.b1 = b1; self.b2 = b2; self.eps = eps
        self.wd = wd; self.no_decay = no_decay

    def step(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        norm = math.sqrt(sum(float((g.astype(np.float64) ** 2).sum()) for g in grads.values()))
        clip = 1.0 / (norm + 1e-12) if norm > 1.0 else 1.0
        for k, g in grads.items():
            g = g * clip
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            vh = self.v[k] / (1 - self.b2 ** self.t)
            if k not in self.no_decay:
                params[k] -= lr * self.wd * params[k]
            params[k] -= lr * mh / (np.sqrt(vh) + self.eps)
        return norm


def batch(data, B, T, rng):
    ix = rng.integers(0, len(data) - T - 1, size=B)
    x = np.stack([data[i:i + T] for i in ix])
    y = np.stack([data[i + 1:i + T + 1] for i in ix])
    return x, y


def sample(model, stoi, words, prompt, n=40, temp=0.9, topk=40, seed=0):
    rng = np.random.default_rng(seed)
    ids = [stoi.get(w, 0) for w in TOKEN_RE.findall(prompt)][-model.cfg["ctx"]:]
    if not ids:
        ids = [0]
    out = []
    for _ in range(n):
        logits, _ = model.forward(np.array([ids[-model.cfg["ctx"]:]]))
        v = logits[0, -1].astype(np.float64)
        v = v / max(temp, 1e-3)
        order = np.argsort(-v)[:topk]
        p = np.exp(v[order] - v[order].max()); p /= p.sum()
        pick = int(rng.choice(order, p=p))
        ids.append(pick); out.append(pick)
    text = []
    for i in out:
        w = words[i] if i < len(words) else "<unk>"
        text.append("" if w in ",.;:!?\"“”‘’" else " ")
        text.append(w)
    return "".join(text).strip()


def detokenize(ids, words):
    s = ""
    for i in ids:
        w = words[i] if i < len(words) else "<unk>"
        s += w if w in ",.;:!?\"“”‘’" else ("\n\n" if w == "\n\n" else " " + w)
    return s.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="/workspace/kindling-work/corpus")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--out", default="/workspace/kindling-work/ckpt")
    ap.add_argument("--gradcheck", action="store_true")
    ap.add_argument("--bench", type=int, default=0)
    ap.add_argument("--seconds", type=float, default=0, help="train until this much wall time has passed, then checkpoint and exit")
    ap.add_argument("--holdout", type=float, default=0.05, help="fraction of each novel held out for validation")
    ap.add_argument("--eval", action="store_true", help="measure validation loss, perplexity and bits per character")
    args = ap.parse_args()

    import glob
    files = sorted(glob.glob(os.path.join(args.corpus, "*.txt")))
    text = load_corpus(files)
    tokens = TOKEN_RE.findall(text)
    vocab_size = 4000
    words, stoi = build_vocab(tokens, vocab_size)
    unk = len(words)
    words = words + ["<unk>"]
    stoi["<unk>"] = unk
    # Held out: the last 5% of each novel, so validation text is never trained on
    # and is still in the same register as the training text.
    train_ids, val_ids, val_chars = [], [], 0
    for f in files:
        ftoks = TOKEN_RE.findall(load_corpus([f]))
        cut = int(len(ftoks) * (1 - args.holdout))
        train_ids += [stoi.get(t, unk) for t in ftoks[:cut]]
        held = ftoks[cut:]
        val_ids += [stoi.get(t, unk) for t in held]
        val_chars += sum(len(t) + 1 for t in held)
    data = np.array(train_ids, dtype=np.int32)
    val = np.array(val_ids, dtype=np.int32)
    print(f"corpus {len(text)} chars, {len(tokens)} tokens, vocab {len(words)}, unk rate {(data == unk).mean():.3f}", flush=True)
    print(f"train {len(data)} tokens, validation {len(val)} tokens / {val_chars} characters held out", flush=True)

    cfg = {"ctx": 64, "d": 128, "heads": 4, "layers": 3, "mlp": 4}
    model = Model(len(words), cfg)
    print("params", model.param_count(), flush=True)

    if args.gradcheck:
        small = {"ctx": 8, "d": 16, "heads": 2, "layers": 2, "mlp": 2}
        m = Model(len(words), small, seed=3, dtype=np.float64)
        x, y = batch(data, 2, small["ctx"], np.random.default_rng(0))
        _, st = m.forward(x, y)
        G, _ = m.backward(None, st)
        rng = np.random.default_rng(1)
        worst = 0.0; worst_key = ''; worst_vals = (0, 0)
        for k in list(m.P):
            flat = m.P[k].reshape(-1)
            for _ in range(min(6, flat.size)):
                j = int(rng.integers(0, flat.size))
                orig = float(flat[j]); eps = 1e-4
                flat[j] = orig + eps
                _, st1 = m.forward(x, y); up = st1[4]
                flat[j] = orig - eps
                _, st2 = m.forward(x, y); dn = st2[4]
                flat[j] = orig
                num = (up - dn) / (2 * eps)
                ana = float(G[k].reshape(-1)[j])
                err = abs(num - ana) / max(1e-6, abs(num) + abs(ana))
                if err > worst: worst, worst_key, worst_vals = err, k, (num, ana)
        print(f"gradcheck worst relative error {worst:.2e} at {worst_key} num={worst_vals[0]:.3e} ana={worst_vals[1]:.3e}")
        return

    if args.bench:
        rng = np.random.default_rng(2)
        t0 = time.time(); n = 0
        for _ in range(args.bench):
            x, y = batch(data, 16, cfg["ctx"], rng)
            _, st = model.forward(x, y)
            model.backward(None, st); n += x.size
        dt = time.time() - t0
        print(f"bench {n/dt:.0f} tokens/s over {args.bench} steps ({dt/args.bench*1000:.0f} ms/step, batch 16 x {cfg['ctx']})", flush=True)
        return

    if args.resume and os.path.exists(args.resume + ".npz"):
        z = np.load(args.resume + ".npz")
        for k in model.P:
            if k in z:
                model.P[k][...] = z[k]
        print("loaded", args.resume, "step", int(z["step"]), flush=True)

    if args.eval:
        T = cfg["ctx"]
        total, n = 0.0, 0
        for start in range(0, len(val) - T - 1, T):
            x = val[start:start + T][None, :]
            y = val[start + 1:start + T + 1][None, :]
            _, st = model.forward(x, y)
            total += float(st[4]); n += 1
        mean_nats_per_token = total / max(1, n)
        # chars per token on the held-out text, so the figure is tokenizer-independent
        cpt = val_chars / max(1, len(val))
        bpc = mean_nats_per_token / math.log(2) / cpt
        print(f"validation: {n} windows, loss {mean_nats_per_token:.4f} nats/token, "
              f"perplexity {math.exp(mean_nats_per_token):.2f}, {cpt:.3f} chars/token, "
              f"{bpc:.3f} bits/char", flush=True)
        return

    opt = Adam(model.P, lr=1e-3, wd=0.1, no_decay=model.no_decay)
    step0 = int(np.load(args.resume + ".npz")["step"]) if (args.resume and os.path.exists(args.resume + ".npz")) else 0
    if step0: print("resuming at step", step0, flush=True)

    rng = np.random.default_rng(7 + step0)
    B = 16
    t0 = time.time(); tokens_seen = 0
    deadline = time.time() + args.seconds if args.seconds else None
    step = step0
    while step < args.steps:
        step += 1
        lr = 1e-3 * min(1.0, step / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        x, y = batch(data, B, cfg["ctx"], rng)
        _, st = model.forward(x, y)
        G, loss = model.backward(None, st)
        opt.step(model.P, G, lr)
        tokens_seen += x.size
        if step % 50 == 0:
            dt = time.time() - t0
            print(f"step {step} loss {loss:.4f} lr {lr:.2e} {tokens_seen/dt:.0f} tok/s", flush=True)
        if step % 500 == 0:
            print("  sample:", sample(model, stoi, words, "It is a truth universally acknowledged", 24), flush=True)
            np.savez(args.out + ".npz", step=step, **model.P)
        if deadline and time.time() > deadline:
            np.savez(args.out + ".npz", step=step, **model.P)
            print(f"time budget reached at step {step}; saved", flush=True)
            return
    np.savez(args.out + ".npz", step=step, **model.P)
    print("saved", args.out + ".npz", flush=True)


main()
