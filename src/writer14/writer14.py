"""Writer model: Qwen3-14B-Base + LoRA that scores log p(text | "Model: <author>", other answers). Plain JAX, TPU v5e-8.

Stage 1 (write): next-token loss on each text after its true author tag.
Stage 2 (tell):  the same text after the true tag and after similar wrong tags; the true one must score highest.
Stage 3 (host):  stage 2 on the official training prompts, with a running average of the weights.
The saved adapter has the format of the public writer stage (writer_lm.py), so it can take the same slot.

  python writer14.py --base DIR --data DIR --out DIR --hours 8.2 [--public DIR]
  python writer14.py --smoke ...   same code on a tiny random model (CPU test)
"""
import argparse, glob, json, math, os, struct, time
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
import ml_dtypes
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

T0 = time.time()
LORA = ["self_attn." + n for n in ("q_proj", "k_proj", "v_proj", "o_proj")] + ["mlp." + n for n in ("gate_proj", "up_proj", "down_proj")]
NORMS = ["input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"]
IN_SHARD = ("self_attn.o_proj", "mlp.down_proj")
TAU = 0.5           # the public stage multiplies the summed log-probabilities by this


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


# ------------------------------------------------------------------ weights
DT = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F16": np.float16}


class Weights:
    """Read safetensors with many readers at once: one reader is slow on a Kaggle mount."""

    def __init__(self, base, threads=16):
        self.where = {}
        for f in sorted(glob.glob(f"{base}/*.safetensors")):
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                head = json.loads(fh.read(n))
            for k, v in head.items():
                if k != "__metadata__":
                    self.where[k] = (f, 8 + n + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"])
        self.pool, self.bytes = ThreadPoolExecutor(threads), 0

    def get(self, key):
        f, off, size, dt, shape = self.where[key]
        buf = bytearray(size)
        view, chunk = memoryview(buf), 32 << 20

        def read(a):
            fd = os.open(f, os.O_RDONLY)
            try:
                b = min(a + chunk, size)
                while a < b:
                    got = os.preadv(fd, [view[a:b]], off + a)
                    assert got > 0, key
                    a += got
            finally:
                os.close(fd)

        list(self.pool.map(read, range(0, size, chunk)))
        self.bytes += size
        return np.frombuffer(buf, DT[dt]).reshape(shape)


def load_base(base, cfg, mesh, dtype):
    W, t, n = Weights(base), time.time(), cfg["num_hidden_layers"]

    def put(arr, spec, dt=dtype):
        return jax.device_put(arr.astype(dt), NamedSharding(mesh, spec))

    out = {"embed": put(W.get("model.embed_tokens.weight"), P(None, "m")), "norm": put(W.get("model.norm.weight"), P(), np.float32)}
    key = "lm_head.weight" if "lm_head.weight" in W.where else "model.embed_tokens.weight"
    out["head"] = put(W.get(key), P("m", None))
    lay = {}
    for k in LORA:
        lay[k] = put(np.stack([W.get(f"model.layers.{i}.{k}.weight") for i in range(n)]),
                     P(None, None, "m") if k in IN_SHARD else P(None, "m", None))
        log(f"  loaded {k}, {W.bytes / 2**30:.1f} GiB, {W.bytes / 2**20 / (time.time() - t):.0f} MB/s")
    for k in NORMS:
        lay[k] = put(np.stack([W.get(f"model.layers.{i}.{k}.weight") for i in range(n)]), P(), np.float32)
    out["layers"] = lay
    return out


# ------------------------------------------------------------------ model
def rms(x, w, eps):
    f = x.astype(jnp.float32)
    return (f * jax.lax.rsqrt(jnp.mean(f * f, -1, keepdims=True) + eps) * w).astype(x.dtype)


def layer(cfg, scale, cons, rope, x, pl):
    p, l = pl
    eps, h, kv = cfg["rms_norm_eps"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    d = cfg.get("head_dim") or cfg["hidden_size"] // h
    B, T, _ = x.shape

    def proj(x, name):
        y = jnp.einsum("bti,oi->bto", x, p[name].astype(x.dtype))
        a, b = l[name + ".A"].astype(x.dtype), l[name + ".B"].astype(x.dtype)
        return y + jnp.einsum("btr,or->bto", jnp.einsum("bti,ri->btr", x, a), b) * jnp.asarray(scale, x.dtype)

    def rot(a):
        half = jnp.concatenate([-a[..., d // 2:], a[..., :d // 2]], -1)
        return a * rope[0].astype(a.dtype) + half * rope[1].astype(a.dtype)

    y = rms(x, p["input_layernorm"], eps)
    q = rot(rms(proj(y, "self_attn.q_proj").reshape(B, T, h, d), p["self_attn.q_norm"], eps))
    k = rot(rms(proj(y, "self_attn.k_proj").reshape(B, T, kv, d), p["self_attn.k_norm"], eps))
    v = proj(y, "self_attn.v_proj").reshape(B, T, kv, d)
    k, v = jnp.repeat(k, h // kv, 2), jnp.repeat(v, h // kv, 2)
    a = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) * d ** -0.5
    a = jnp.where(jnp.tril(jnp.ones((T, T), bool)), a, -1e30)
    o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(a, -1).astype(x.dtype), v).reshape(B, T, h * d)
    x = cons(x + proj(o, "self_attn.o_proj"))
    y = rms(x, p["post_attention_layernorm"], eps)
    return cons(x + proj(jax.nn.silu(proj(y, "mlp.gate_proj")) * proj(y, "mlp.up_proj"), "mlp.down_proj")), None


def text_logp(cfg, base, lora, ids, start, end, scale=2.0, dtype=jnp.bfloat16, cons=lambda x: x, chunk=64):
    """Sum of log p(token) over the text, positions start..end-1, for every sequence (B,)."""
    B, T = ids.shape
    d = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
    theta = cfg.get("rope_theta") or cfg["rope_parameters"]["rope_theta"]
    f = jnp.arange(T, dtype=jnp.float32)[:, None] / theta ** (jnp.arange(0, d, 2, dtype=jnp.float32) / d)
    rope = [jnp.concatenate([z, z], -1)[None, :, None, :] for z in (jnp.cos(f), jnp.sin(f))]
    x = cons(base["embed"][ids].astype(dtype))
    x, _ = jax.lax.scan(jax.checkpoint(partial(layer, cfg, scale, cons, rope)), x, (base["layers"], lora))
    x = rms(x, base["norm"], cfg["rms_norm_eps"])
    pos = jnp.arange(1, T + 1)
    want = ((pos >= start[:, None]) & (pos < end[:, None])).astype(jnp.float32)     # state t predicts token t+1
    nxt = jnp.concatenate([ids[:, 1:], ids[:, :1]], 1)

    @jax.checkpoint
    def part(xs):
        h, y, w = xs
        z = jnp.einsum("btd,vd->btv", h, base["head"].astype(h.dtype)).astype(jnp.float32)
        return ((jnp.take_along_axis(z, y[..., None], -1)[..., 0] - jax.nn.logsumexp(z, -1)) * w).sum(1)

    cut = lambda a: jnp.moveaxis(a.reshape(B, T // chunk, chunk, *a.shape[2:]), 1, 0)
    return jax.lax.map(part, (cut(x), cut(nxt), cut(want))).sum(0)


def init_lora(cfg, base, rank, seed=0):
    rng, out = np.random.default_rng(seed), {}
    for k in LORA:
        n, o, i = base["layers"][k].shape
        out[k + ".A"] = rng.normal(0, 1 / math.sqrt(3 * i), (n, rank, i)).astype(np.float32)
        out[k + ".B"] = np.zeros((n, o, rank), np.float32)
    return out


# ------------------------------------------------------------------ data
class Data:
    """Output of prep14.py: tokens of every text, label, weight, prompt and split, and the fixed pieces of the format."""

    def __init__(self, path):
        z = np.load(f"{path}/tokens.npz")
        self.tok, self.off = z["tok"], z["off"]
        self.label, self.weight, self.prompt, self.split = z["label"], z["weight"], z["prompt"], z["split"]
        self.meta = json.load(open(f"{path}/data_meta.json"))
        self.labels, self.cfg = self.meta["labels"], self.meta["cfg"]
        fam = np.array([l.split("-")[0].rstrip("0123456789.") for l in self.labels])
        same = (fam[:, None] == fam[None]) & ~np.eye(len(fam), dtype=bool)
        # Wrong tags are mostly siblings, where the errors are.
        self.near = np.where(same, 1.0, 0.15) * ~np.eye(len(fam), dtype=bool)
        self.by = {}
        for i in np.argsort(self.prompt, kind="stable"):
            self.by.setdefault(int(self.prompt[i]), []).append(int(i))

    def text(self, i, cap):
        return self.tok[self.off[i]:self.off[i + 1]][:cap].tolist()

    def context(self, mates, pieces):
        """Same rules as writer_lm.py."""
        C, out = self.cfg["context"], []
        for k, m in enumerate(mates[:C["most"]]):
            e = pieces["mark"][k] + self.text(m, C["max_mate"]) + pieces["end"]
            out = out or list(pieces["first"])
            if len(out) + len(e) > C["max_tokens"] + 12:
                break
            out += e
        return out if len(out) > len(pieces["first"]) else []

    def mates(self, i, rng, odds):
        k = rng.choice(len(odds), p=odds)
        o = [j for j in self.by[int(self.prompt[i])] if j != i and self.split[j] == self.split[i]]
        return [o[j] for j in rng.permutation(len(o))[:k]]

    def plan(self, rows, rng, odds, cands, buckets, tokens, step=2):
        """Batches [(L, [(row, context, tags), ...])]. cands 1: true tag; n: true tag first, then n-1 wrong; 0: all tags."""
        bins, out, pieces = {L: [] for L in buckets}, [], self.meta["pieces"]
        nl, tag = len(self.labels), max(map(len, pieces["tags"]))
        for i in rows:
            ctx, y = self.context(self.mates(i, rng, odds), pieces), int(self.label[i])
            if cands:
                p = self.near[y] / self.near[y].sum()
                tags = [y] + (rng.choice(nl, cands - 1, replace=False, p=p).tolist() if cands > 1 else [])
            else:
                tags = list(range(nl))
            n = len(ctx) + tag + min(self.cfg["max_text_tokens"], int(self.off[i + 1] - self.off[i]))
            bins[next(L for L in buckets if n <= L)].append((int(i), ctx, tags))
        width = cands or nl
        for L, items in bins.items():
            per = max(1, tokens // L // width)
            while per * width % step:
                per += 1
            out += [(L, per, items[a:a + per]) for a in range(0, len(items), per)]
        return [out[i] for i in rng.permutation(len(out))]

    def batch(self, L, per, items):
        pieces, width = self.meta["pieces"], len(items[0][2])
        ids = np.zeros((per * width, L), np.int32)
        start, end = np.ones(per * width, np.int32), np.ones(per * width, np.int32)
        w, row = np.zeros(per, np.float32), np.full(per, -1)
        for a, (i, ctx, tags) in enumerate(items):
            x = self.text(i, self.cfg["max_text_tokens"])
            w[a], row[a] = self.weight[i], i
            for b, t in enumerate(tags):
                head = ctx + pieces["tags"][t]
                r = a * width + b
                ids[r, :len(head) + len(x)] = head + x
                start[r], end[r] = len(head), len(head) + len(x)
        return dict(ids=ids, start=start, end=end, w=w), row


# ------------------------------------------------------------------ adapters in the public format
def save_adapter(path, lora, data, results, rank):
    from safetensors.numpy import save_file
    os.makedirs(path, exist_ok=True)
    t = {k: np.asarray(v) for k, v in jax.device_get(lora).items()}
    assert all(np.isfinite(v).all() for v in t.values()), "non-finite weights"
    save_file({f"model.layers.{i}.{k[:-2]}.lora_{k[-1]}": np.ascontiguousarray(v[i].astype(np.float32)) for k, v in t.items()
               for i in range(len(v))}, f"{path}/adapter.tmp")
    os.replace(f"{path}/adapter.tmp", f"{path}/adapter_c1.safetensors")
    json.dump(dict(data.cfg, base="14b-base", r=rank, alpha=2 * rank, tags=data.labels), open(f"{path}/adapter_c1.json", "w"), indent=1)
    json.dump(dict(results=results, counts=data.meta.get("counts")), open(f"{path}/results.json", "w"), indent=1)
    log("saved", path)


def load_adapter(path, cfg):
    """float32 numpy LoRA tree from an adapter in the public format."""
    W = Weights(path)
    pre = next(k for k in W.where if k.endswith("layers.0.self_attn.q_proj.lora_A"))[:-len("layers.0.self_attn.q_proj.lora_A")]
    return {f"{k}.{s}": np.stack([W.get(f"{pre}layers.{i}.{k}.lora_{s}") for i in range(cfg["num_hidden_layers"])]).astype(np.float32)
            for k in LORA for s in "AB"}


# ------------------------------------------------------------------ training
def main():
    ap = argparse.ArgumentParser()
    for k in ("base", "data", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--public", default="", help="adapter to score on the same held-out texts, for comparison")
    ap.add_argument("--hours", type=float, default=8.2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.base}/config.json"))
    assert cfg["model_type"] == "qwen3" and not cfg.get("attention_bias")
    devs = jax.devices()
    log("devices", len(devs), devs[0].platform, devs[0].device_kind)
    assert a.smoke or (devs[0].platform == "tpu" and len(devs) == 8), "this run needs a TPU v5e-8"
    mesh = Mesh(np.array(devs).reshape(2, 4), ("d", "m"))
    dtype = jnp.float32 if a.smoke else jnp.bfloat16
    rep, row_s = NamedSharding(mesh, P()), lambda x: NamedSharding(mesh, P("d", *[None] * (x.ndim - 1)))
    cons = lambda x: jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P("d", None, None)))
    data = Data(a.data)
    log("texts", len(data.label), "by split", np.bincount(data.split).tolist())
    base = load_base(a.base, cfg, mesh, np.float32 if a.smoke else ml_dtypes.bfloat16)
    buckets = [64, 128, 192] if a.smoke else [192, 256, 384, 512, 832]
    lora = jax.device_put(init_lora(cfg, base, a.rank), rep)
    zeros = lambda: jax.tree.map(jnp.zeros_like, lora)
    fresh = lambda: {"m": zeros(), "v": zeros(), "t": jax.device_put(np.int32(0), rep)}
    logp = partial(text_logp, cfg, dtype=dtype, cons=cons)
    # per text w is a weight, everything else has one row per sequence
    put = lambda b: {k: jax.device_put(v, rep if k == "w" else row_s(v)) for k, v in b.items()}

    def loss_fn(lora, base, b, tell):
        s = logp(base, lora, b["ids"], b["start"], b["end"])
        w = b["w"]
        s = s.reshape(w.shape[0], -1)
        n = (b["end"] - b["start"]).reshape(s.shape)[:, 0]
        write = -(s[:, 0] / jnp.maximum(n, 1) * w).sum() / jnp.maximum(w.sum(), 1e-6)
        if s.shape[1] == 1:
            return write, (write, jnp.float32(0))
        ce = -(jax.nn.log_softmax(TAU * s)[:, 0] * w).sum() / jnp.maximum(w.sum(), 1e-6)
        acc = ((s.argmax(1) == 0) * (w > 0)).sum() / jnp.maximum((w > 0).sum(), 1)
        return tell * ce + 0.3 * write, (ce, acc)

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_step(lora, opt, base, b, lr, tell):
        (_, (loss, acc)), g = jax.value_and_grad(loss_fn, has_aux=True)(lora, base, b, tell)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)))
        ok = jnp.isfinite(gn)
        clip = jnp.where(ok, jnp.minimum(1.0, 1.0 / (gn + 1e-6)), 0.0)
        g = jax.tree.map(lambda x: jnp.where(ok, x, 0.0) * clip, g)
        t = opt["t"] + ok
        m = jax.tree.map(lambda m, x: jnp.where(ok, 0.9 * m + 0.1 * x, m), opt["m"], g)
        v = jax.tree.map(lambda v, x: jnp.where(ok, 0.999 * v + 0.001 * x * x, v), opt["v"], g)
        c1, c2 = 1 - 0.9 ** jnp.maximum(t, 1), 1 - 0.999 ** jnp.maximum(t, 1)
        new = jax.tree.map(lambda p, m, v: p - ok * lr * (m / c1 / (jnp.sqrt(v / c2) + 1e-8) + 0.01 * p), lora, m, v)
        return new, {"m": m, "v": v, "t": t}, loss, acc, gn

    eval_step = jax.jit(lambda lora, base, b: logp(base, lora, b["ids"], b["start"], b["end"]))
    ema_step = jax.jit(lambda e, p: jax.tree.map(lambda x, y: 0.98 * x + 0.02 * y, e, p))

    host = np.flatnonzero(data.split == 2)
    pool = np.flatnonzero(data.split == 3)
    pool = np.concatenate([np.random.default_rng(5).permutation(pool[data.label[pool] == c])[:10 if a.smoke else 60]
                           for c in range(len(data.labels))])
    held = {"fresh": pool, "host": host}
    log("held-out texts scored", {k: len(v) for k, v in held.items()})
    results = {}

    def evaluate(lora, name, parts=("host", "fresh"), d=data):
        """Every held-out text under all 18 tags, with 0 to 2 other answers as context (the same draw each time)."""
        for part in parts:
            rows = held[part]
            t, S = time.time(), np.full((len(rows), len(d.labels)), np.nan)
            at = {int(r): i for i, r in enumerate(rows)}
            for L, per, items in d.plan(rows, np.random.default_rng(11), [0.4, 0.3, 0.3], 0, buckets, 2 * a.tokens):
                if time.time() - T0 > (a.hours + 0.35) * 3600:      # Kaggle stops at 9 hours and would drop the trained model
                    log(f"no time left to score {name} on {part}")
                    return
                b, row = d.batch(L, per, items)
                s = np.asarray(eval_step(lora, base, put(b))).reshape(per, -1)
                for r, v in zip(row, s):
                    if r >= 0:
                        S[at[int(r)]] = v
            assert np.isfinite(S).all()
            y, z = d.label[rows], TAU * S
            z = z - z.max(1, keepdims=True)
            z = z - np.log(np.exp(z).sum(1, keepdims=True))
            hit = z.argmax(1) == y
            fam = np.array([l.split("-")[0].rstrip("0123456789.") for l in d.labels])
            inside = {f: float(np.mean([(np.where(fam == f, z[i], -1e9).argmax() == y[i]) for i in np.flatnonzero(fam[y] == f)]))
                      for f in dict.fromkeys(fam) if (fam == f).sum() > 1 and (fam[y] == f).any()}
            res = dict(balanced_accuracy=float(np.mean([hit[y == c].mean() for c in np.unique(y)])),
                       logloss=float(-z[np.arange(len(y)), y].mean()), inside=inside)
            results[f"{name}_on_{part}"] = res
            np.savez(f"{a.out}/writer_{name}_{part}.npz", rows=rows, s=S, label=y, prompt=d.prompt[rows])
            log(f"EVAL {name} on {part}: {len(rows)} texts, balanced accuracy {res['balanced_accuracy']:.4f}, logloss {res['logloss']:.4f}, "
                f"inside {({k: round(v, 3) for k, v in inside.items()})}, {time.time() - t:.0f} s")

    def stage(lora, opt, name, rows, odds, cands, epochs, lr, end_h, ema=False):
        """The learning rate falls with the time used or the steps done, whichever is further, so it always finishes."""
        rng, plan = np.random.default_rng(len(name)), []
        for _ in range(epochs):
            plan += data.plan(rng.permutation(rows), rng, odds, cands, buckets, a.tokens)
        if a.smoke:
            plan = plan[:40]
        avg = jax.tree.map(jnp.copy, lora) if ema else None
        t1, seen, shown, saved, hist = time.time(), set(), 0, time.time(), []
        log(f"stage {name}: at most {len(plan)} steps, until hour {end_h:.1f}")
        now = t1
        for i, (L, per, items) in enumerate(plan):
            frac = max(i / len(plan), (now - t1) / max(1.0, end_h * 3600 - (t1 - T0)))
            if frac >= 1:
                log("stage stopped by the clock at step", i)
                break
            f = min(1.0, (i + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            b, _ = data.batch(L, per, items)
            lora, opt, loss, acc, gn = train_step(lora, opt, base, put(b), jnp.float32(lr * f), jnp.float32(1.0))
            if ema:
                avg = ema_step(avg, lora)
            hist.append((loss, acc, gn, b["ids"].size, int((b["end"] - b["start"]).sum())))
            if L not in seen:
                loss.block_until_ready()
                seen.add(L)
                m = devs[0].memory_stats() or {}
                log(f"  first {b['ids'].shape} step done, peak chip memory {m.get('peak_bytes_in_use', 0) / 2**30:.1f} GiB")
            if (i + 1) % (10 if a.smoke else 50) == 0:
                h = np.array([[float(z) for z in r] for r in hist])
                now = time.time()
                log(f"  {name} {i + 1}/{len(plan)} loss {h[:, 0].mean():.4f} acc {h[:, 1].mean():.4f} grad {h[:, 2].mean():.2f} "
                    f"skipped {(~np.isfinite(h[:, 2])).sum()} | {h[:, 3].sum() / (now - (shown or t1)):.0f} tok/s | {frac:.0%}")
                results.setdefault(name, []).append([i + 1, float(h[:, 0].mean()), float(h[:, 1].mean())])
                shown, hist = now, []
                if not a.smoke and now - saved > 2700:
                    save_adapter(f"{a.out}/ckpt", lora, data, results, a.rank)
                    saved = time.time()
        return avg if ema else lora

    train, official = np.flatnonzero(data.split == 0), np.flatnonzero(data.split == 1)
    odds = [0.4, 0.3, 0.2, 0.1]
    H = a.hours
    lora = stage(lora, fresh(), "write", train, odds, 1, 1, 3e-3 if a.smoke else 1e-4, H * 0.46)
    save_adapter(f"{a.out}/ckpt", lora, data, results, a.rank)
    evaluate(lora, "write", ("host",))
    lora = stage(lora, fresh(), "tell", train, odds, 4, 1, 1e-3 if a.smoke else 5e-5, H * 0.84)
    save_adapter(f"{a.out}/ckpt", lora, data, results, a.rank)
    evaluate(lora, "tell")
    lora = stage(lora, fresh(), "host", official, odds, 4, 2, 2e-5, H * 0.94, ema=True)
    save_adapter(f"{a.out}/writer14", lora, data, results, a.rank)
    evaluate(lora, "final")
    save_adapter(f"{a.out}/writer14", lora, data, results, a.rank)
    if a.public:
        try:                                # only a comparison: a failure here must not lose the trained model
            pc = json.load(open(f"{a.public}/adapter_c1.json"))
            assert pc["r"] == a.rank and pc["alpha"] == 2 * a.rank and sorted(pc["tags"]) == sorted(data.labels)
            same = pc["prefix"] == data.cfg["prefix"] and pc["context"] == data.cfg["context"] and pc["max_text_tokens"] == data.cfg["max_text_tokens"]
            log("public writer: same text format as ours:", same)
            evaluate(jax.device_put(load_adapter(a.public, cfg), rep), "public")
            save_adapter(f"{a.out}/writer14", lora, data, results, a.rank)
        except Exception as e:
            log("public writer not scored:", repr(e))
    log("DONE", json.dumps({k: v for k, v in results.items() if "_on_" in k}))


if __name__ == "__main__":
    main()
