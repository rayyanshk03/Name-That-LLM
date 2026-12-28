"""Group reader on Qwen3.8-27B: LoRA training in plain JAX, for one Kaggle TPU v5e-8 session.

One sequence holds up to 6 answers to the same prompt:  header  answer<eos>  answer<eos> ...
Qwen3.8 reads left to right (3 of 4 layers are recurrent), so an answer sees the ones before it.
Per answer we take the state at its <eos> and the mean over its tokens at three depths, then two linear heads:
`plain` on that vector, `centered` on the vector minus the mean of its group.

  python train27.py --base DIR --data DIR --out DIR --hours 8.2
  python train27.py --smoke ...    same code on a tiny random model (CPU test)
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
K = 6
NL = 18
OUT_SHARD = ("in_proj_qkv", "in_proj_z", "q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
IN_SHARD = ("out_proj", "o_proj", "down_proj")
LORA_LIN = ["linear_attn." + n for n in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")]
LORA_FULL = ["self_attn." + n for n in ("q_proj", "k_proj", "v_proj", "o_proj")]
LORA_MLP = ["mlp." + n for n in ("gate_proj", "up_proj", "down_proj")]
LIN_KEYS = [n + ".weight" for n in LORA_LIN + LORA_MLP] + ["linear_attn.A_log", "linear_attn.dt_bias",
            "linear_attn.conv1d.weight", "linear_attn.norm.weight", "input_layernorm.weight", "post_attention_layernorm.weight"]
FULL_KEYS = [n + ".weight" for n in LORA_FULL + LORA_MLP] + ["self_attn.q_norm.weight", "self_attn.k_norm.weight",
             "input_layernorm.weight", "post_attention_layernorm.weight"]


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


# ------------------------------------------------------------------ weights
DT = {"BF16": ml_dtypes.bfloat16, "F32": np.float32, "F16": np.float16}


class Weights:
    """Read safetensors with many readers at once: one reader gets as little as 25 MB/s from a Kaggle mount."""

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


def spec_of(name, ndim):
    """Which axis of a (stacked) weight is split over the 8 chips."""
    s = [None] * ndim
    if any(f".{n}." in name for n in OUT_SHARD):
        s[-2] = "m"
    elif any(f".{n}." in name for n in IN_SHARD) or name == "embed":
        s[-1] = "m"
    return P(*s)


def load_base(base, cfg, mesh, dtype, prefix="model.language_model."):
    W, out, t = Weights(base), {"lin": {}, "full": {}}, time.time()
    nb = cfg["num_hidden_layers"] // 4

    def put(name, arr):
        if any(x in name for x in ("A_log", "dt_bias", "norm")):
            arr = arr.astype(np.float32)
        else:
            arr = arr.astype(dtype)
        return jax.device_put(arr, NamedSharding(mesh, spec_of(name, arr.ndim)))

    out["embed"] = put("embed", W.get(prefix + "embed_tokens.weight"))
    out["norm"] = put("norm", W.get(prefix + "norm.weight"))
    for k in LIN_KEYS:
        out["lin"][k] = put(k, np.stack([np.stack([W.get(f"{prefix}layers.{4 * b + j}.{k}") for j in range(3)]) for b in range(nb)]))
        log(f"  loaded {k}, {W.bytes / 2**30:.1f} GiB, {W.bytes / 2**20 / (time.time() - t):.0f} MB/s")
    for k in FULL_KEYS:
        out["full"][k] = put(k, np.stack([W.get(f"{prefix}layers.{4 * b + 3}.{k}") for b in range(nb)]))
    log(f"base loaded, {W.bytes / 2**30:.1f} GiB in {time.time() - t:.0f} s")
    return out


# ------------------------------------------------------------------ model
def rms(x, w, eps):
    f = x.astype(jnp.float32)
    return (f * jax.lax.rsqrt(jnp.mean(f * f, -1, keepdims=True) + eps) * (1.0 + w)).astype(x.dtype)


def proj(x, p, l, name, scale):
    y = jnp.einsum("bti,oi->bto", x, p[name + ".weight"].astype(x.dtype))
    if l is not None:
        a, b = l[name + ".A"].astype(x.dtype), l[name + ".B"].astype(x.dtype)
        y = y + jnp.einsum("btr,or->bto", jnp.einsum("bti,ri->btr", x, a), b) * jnp.asarray(scale, x.dtype)
    return y


def delta_rule(q, k, v, g, beta, C=64):
    """Gated delta rule in chunks. q,k: (B,T,H,dk) v: (B,T,H,dv) g,beta: (B,T,H). T must be a multiple of C."""
    q, k, v = [jnp.moveaxis(x.astype(jnp.float32), 1, 2) for x in (q, k, v)]
    g, beta = [jnp.moveaxis(x.astype(jnp.float32), 1, 2) for x in (g, beta)]
    q = q * jax.lax.rsqrt(jnp.sum(q * q, -1, keepdims=True) + 1e-6) * q.shape[-1] ** -0.5
    k = k * jax.lax.rsqrt(jnp.sum(k * k, -1, keepdims=True) + 1e-6)
    B, H, T, dk = k.shape
    dv, N = v.shape[-1], T // C
    q, k, v = [x.reshape(B, H, N, C, -1) for x in (q, k, v)]
    g, beta = g.reshape(B, H, N, C), beta.reshape(B, H, N, C)
    cum = jnp.cumsum(g, 3)
    low = jnp.tril(jnp.ones((C, C), bool))
    pair = jnp.where(low, jnp.exp(jnp.minimum(cum[..., :, None] - cum[..., None, :], 0.0)), 0.0)
    kb, vb = k * beta[..., None], v * beta[..., None]
    kt = jnp.swapaxes(k, -1, -2)
    ut = (kb @ kt) * pair
    intra = (q @ kt) * pair
    rhs = jnp.concatenate([vb, kb * jnp.exp(cum)[..., None]], -1)
    sol = jax.lax.linalg.triangular_solve(ut, rhs, left_side=True, lower=True, unit_diagonal=True)
    new_v, k_cum = sol[..., :dv], sol[..., dv:]
    q = q * jnp.exp(cum)[..., None]
    k = k * jnp.exp(cum[..., -1:] - cum)[..., None]
    dec = jnp.exp(cum[..., -1])[..., None, None]

    def step(S, xs):
        nv, kc, qi, ki, ia, d = xs
        vn = nv - kc @ S
        return S * d + jnp.swapaxes(ki, -1, -2) @ vn, qi @ S + ia @ vn

    xs = tuple(jnp.moveaxis(x, 2, 0) for x in (new_v, k_cum, q, k, intra, dec))
    _, o = jax.lax.scan(step, jnp.zeros((B, H, dk, dv), jnp.float32), xs)
    return jnp.moveaxis(jnp.moveaxis(o, 0, 2).reshape(B, H, T, dv), 1, 2)


def linear_attn(cfg, p, l, x, scale):
    B, T, _ = x.shape
    hk, hv = cfg["linear_num_key_heads"], cfg["linear_num_value_heads"]
    dk, dv = cfg["linear_key_head_dim"], cfg["linear_value_head_dim"]
    pr = lambda n: proj(x, p, l, "linear_attn." + n, scale)
    m, w = pr("in_proj_qkv"), p["linear_attn.conv1d.weight"][:, 0, :].astype(x.dtype)
    n = w.shape[-1]
    pad = jnp.pad(m, ((0, 0), (n - 1, 0), (0, 0)))
    m = jax.nn.silu(sum(pad[:, i:i + T] * w[:, i] for i in range(n)))
    q, k, v = jnp.split(m, [hk * dk, 2 * hk * dk], -1)
    q, k = [jnp.repeat(a.reshape(B, T, hk, dk), hv // hk, 2) for a in (q, k)]
    beta = jax.nn.sigmoid(pr("in_proj_b").astype(jnp.float32))
    g = -jnp.exp(p["linear_attn.A_log"]) * jax.nn.softplus(pr("in_proj_a").astype(jnp.float32) + p["linear_attn.dt_bias"])
    o = delta_rule(q, k, v.reshape(B, T, hv, dv), g, beta)
    o = o * jax.lax.rsqrt(jnp.mean(o * o, -1, keepdims=True) + cfg["rms_norm_eps"]) * p["linear_attn.norm.weight"]
    o = o * jax.nn.silu(pr("in_proj_z").reshape(B, T, hv, dv).astype(jnp.float32))
    return proj(o.reshape(B, T, hv * dv).astype(x.dtype), p, l, "linear_attn.out_proj", scale)


def full_attn(cfg, p, l, x, scale):
    B, T, _ = x.shape
    h, kv, d, eps = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], cfg["rms_norm_eps"]
    pr = lambda n: proj(x, p, l, "self_attn." + n, scale)
    q, gate = jnp.split(pr("q_proj").reshape(B, T, h, 2 * d), 2, -1)
    q = rms(q, p["self_attn.q_norm.weight"], eps)
    k = rms(pr("k_proj").reshape(B, T, kv, d), p["self_attn.k_norm.weight"], eps)
    v = pr("v_proj").reshape(B, T, kv, d)
    r = int(d * cfg["rope_parameters"].get("partial_rotary_factor", 1.0))
    f = jnp.arange(T, dtype=jnp.float32)[:, None] / cfg["rope_parameters"]["rope_theta"] ** (jnp.arange(0, r, 2, dtype=jnp.float32) / r)
    c, s = [jnp.concatenate([z, z], -1)[None, :, None, :].astype(x.dtype) for z in (jnp.cos(f), jnp.sin(f))]

    def rot(a):
        b, rest = a[..., :r], a[..., r:]
        half = jnp.concatenate([-b[..., r // 2:], b[..., :r // 2]], -1)
        return jnp.concatenate([b * c + half * s, rest], -1)

    q, k = rot(q), rot(k)
    k, v = jnp.repeat(k, h // kv, 2), jnp.repeat(v, h // kv, 2)
    a = jnp.einsum("bqhd,bkhd->bhqk", q, k).astype(jnp.float32) * d ** -0.5
    a = jnp.where(jnp.tril(jnp.ones((T, T), bool)), a, -1e30)
    o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(a, -1).astype(x.dtype), v) * jax.nn.sigmoid(gate)
    return proj(o.reshape(B, T, h * d), p, l, "self_attn.o_proj", scale)


def layer(cfg, mixer, scale, cons, x, p, l):
    eps = cfg["rms_norm_eps"]
    x = x + mixer(cfg, p, l, rms(x, p["input_layernorm.weight"], eps), scale)
    y = rms(x, p["post_attention_layernorm.weight"], eps)
    y = jax.nn.silu(proj(y, p, l, "mlp.gate_proj", scale)) * proj(y, p, l, "mlp.up_proj", scale)
    return cons(x + proj(y, p, l, "mlp.down_proj", scale))


def forward(cfg, base, lora, ids, start, end, scale=2.0, dtype=jnp.bfloat16, cons=lambda x: x):
    """Pooled states (blocks, B, K, 2, D): state at <eos> (index `end`) and mean of tokens start..end-1."""
    pos = jnp.arange(ids.shape[1])
    seg = ((pos >= start[..., None]) & (pos < end[..., None])).astype(jnp.float32)
    seg = seg / jnp.maximum(seg.sum(-1, keepdims=True), 1)
    x = cons(base["embed"][ids].astype(dtype))
    lin = jax.checkpoint(partial(layer, cfg, linear_attn, scale, cons))
    full = jax.checkpoint(partial(layer, cfg, full_attn, scale, cons))

    def pool(h):
        h = h.astype(jnp.float32)
        eos = jnp.take_along_axis(h, end[..., None], 1)
        return jnp.stack([eos, jnp.einsum("bkt,btd->bkd", seg, h)], 2)

    def block(x, pl):
        p, l = pl
        for j in range(3):
            x = lin(x, {k: v[j] for k, v in p["lin"].items()}, None if l is None else {k: v[j] for k, v in l["lin"].items()})
        x = full(x, p["full"], None if l is None else l["full"])
        return x, pool(x)

    x, taps = jax.lax.scan(block, x, ({"lin": base["lin"], "full": base["full"]}, lora))
    return taps, pool(rms(x, base["norm"], cfg["rms_norm_eps"]))


def tap_blocks(nb):
    return sorted({max(0, nb // 2 - 1), max(0, 3 * nb // 4 - 1)})


def heads(tr, taps, last, present, nb):
    """taps -> plain and centered logits (B, K, 18)."""
    z = jnp.concatenate([taps[jnp.array(tap_blocks(nb))], last[None]], 0)      # (3, B, K, 2, D)
    n, B, k, _, D = z.shape
    z = jnp.moveaxis(z, 0, 2).reshape(B, k, 2 * n, D)
    z = z - z.mean(-1, keepdims=True)
    z = z * jax.lax.rsqrt(jnp.mean(z * z, -1, keepdims=True) + 1e-5) * tr["ln_w"] + tr["ln_b"]
    z = z.reshape(B, k, -1) * (2 * n) ** -0.5
    m = present[..., None].astype(jnp.float32)
    cnt = jnp.maximum(m.sum(1, keepdims=True), 1)
    c = (z - (z * m).sum(1, keepdims=True) / cnt) * jnp.sqrt(cnt / jnp.maximum(cnt - 1, 1))
    return z @ tr["plain_w"].T + tr["plain_b"], c @ tr["cent_w"].T + tr["cent_b"]


def init_trainable(cfg, base, rank, seed=0):
    nb, D, rng = cfg["num_hidden_layers"] // 4, cfg["hidden_size"], np.random.default_rng(seed)
    lora = {"lin": {}, "full": {}}
    for part, names in (("lin", LORA_LIN + LORA_MLP), ("full", LORA_FULL + LORA_MLP)):
        for n in names:
            *lead, o, i = base[part][n + ".weight"].shape
            lora[part][n + ".A"] = rng.normal(0, 1 / math.sqrt(3 * i), (*lead, rank, i)).astype(np.float32)
            lora[part][n + ".B"] = np.zeros((*lead, o, rank), np.float32)
    n = 2 * (len(tap_blocks(nb)) + 1)
    head = dict(ln_w=np.ones((n, D), np.float32), ln_b=np.zeros((n, D), np.float32))
    for h in ("plain", "cent"):
        head[h + "_w"], head[h + "_b"] = np.zeros((NL, n * D), np.float32), np.zeros(NL, np.float32)
    return {"lora": lora, "head": head}


# ------------------------------------------------------------------ data
class Data:
    """Tokenised answers from prep27.py: flat token array, offsets, and per answer label, weight, prompt and split."""

    def __init__(self, path):
        z = np.load(f"{path}/tokens.npz")
        self.tok, self.off = z["tok"], z["off"]
        self.label, self.weight, self.prompt, self.split = z["label"], z["weight"], z["prompt"], z["split"]
        meta = json.load(open(f"{path}/data_meta.json"))
        self.header, self.eos, self.labels, self.meta = meta["header"], meta["eos"], meta["labels"], meta

    def ids(self, i, cap=480):
        return self.tok[self.off[i]:self.off[i + 1]][:cap]

    def clusters(self, split, rng, sizes, max_len):
        """Random groups of answers to one prompt, in random order."""
        rows = np.flatnonzero(self.split == split)
        rows = rows[rng.permutation(len(rows))]
        rows = rows[np.argsort(self.prompt[rows], kind="stable")]
        out = []
        for g in np.split(rows, np.flatnonzero(np.diff(self.prompt[rows])) + 1):
            i = 0
            while i < len(g):
                k, cur, n = rng.choice(len(sizes), p=sizes) + 1, [], len(self.header)
                while i < len(g) and len(cur) < k:
                    t = min(480, self.off[g[i] + 1] - self.off[g[i]]) + 1
                    if cur and n + t > max_len:
                        break
                    cur.append(int(g[i])); n += t; i += 1
                out.append((cur, n))
        return out

    def batch(self, group, L, B):
        ids = np.full((B, L), self.eos, np.int32)
        a = {k: np.zeros((B, K), np.int32) for k in ("start", "end", "label")}
        a["weight"], a["row"] = np.zeros((B, K), np.float32), np.full((B, K), -1)
        for b, (rows, _) in enumerate(group):
            n = len(self.header)
            ids[b, :n] = self.header
            for k, r in enumerate(rows):
                t = self.ids(r)
                ids[b, n:n + len(t)] = t
                a["start"][b, k], a["end"][b, k] = n, n + len(t)
                a["label"][b, k], a["weight"][b, k], a["row"][b, k] = self.label[r], self.weight[r], r
                n += len(t) + 1
        return dict(ids=ids, **a)

    def batches(self, split, rng, sizes, buckets, tokens, fill=False):
        """Batches of equal token count, one length bucket each. fill: keep part-filled batches (evaluation)."""
        bins, out = {L: [] for L in buckets}, []
        for c in self.clusters(split, rng, sizes, buckets[-1]):
            bins[next(L for L in buckets if c[1] <= L)].append(c)
        for L, cs in bins.items():
            B = max(8, tokens // L // 8 * 8)
            for i in range(0, len(cs), B):
                if fill or i + B <= len(cs):
                    out.append((L, B, cs[i:i + B]))
        return [out[i] for i in rng.permutation(len(out))]


# ------------------------------------------------------------------ training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default="")
    ap.add_argument("--hours", type=float, default=8.2)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--tokens", type=int, default=12288)
    ap.add_argument("--pool_epochs", type=int, default=2)
    ap.add_argument("--host_epochs", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    cfg = json.load(open(f"{a.base}/config.json"))
    cfg = cfg.get("text_config", cfg)
    assert [t == "full_attention" for t in cfg["layer_types"]] == [i % 4 == 3 for i in range(cfg["num_hidden_layers"])]
    devs = jax.devices()
    log("devices", len(devs), devs[0].platform, devs[0].device_kind)
    assert a.smoke or (devs[0].platform == "tpu" and len(devs) == 8), "this run needs a TPU v5e-8"
    mesh, nb = Mesh(np.array(devs), ("m",)), cfg["num_hidden_layers"] // 4
    dtype = jnp.float32 if a.smoke else jnp.bfloat16
    rep = NamedSharding(mesh, P())
    cons = lambda x: jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P(None, None, "m")))
    data = Data(a.data)
    log("answers", len(data.label), "by split", np.bincount(data.split).tolist())
    base = load_base(a.base, cfg, mesh, np.float32 if a.smoke else ml_dtypes.bfloat16)
    tr = init_trainable(cfg, base, a.rank)
    if a.init:
        tr = load_ckpt(a.init, tr)
        log("continued from", a.init)
    tr = jax.device_put(tr, rep)
    zeros = lambda: jax.device_put(jax.tree.map(np.zeros_like, jax.device_get(tr)), rep)
    opt = {"m": zeros(), "v": zeros(), "t": jax.device_put(np.int32(0), rep)}
    buckets = [128, 256] if a.smoke else [256, 512, 1024, 1536]

    def score(tr, base, b):
        taps, last = forward(cfg, base, tr["lora"], b["ids"], b["start"], b["end"], dtype=dtype, cons=cons)
        return heads(tr["head"], taps, last, b["weight"] > 0, nb)

    def loss_fn(tr, base, b, eps=0.05):
        plain, cent = score(tr, base, b)
        y = jax.nn.one_hot(b["label"], NL) * (1 - eps) + eps / NL
        w = b["weight"]
        multi = ((w > 0).sum(1, keepdims=True) > 1) * w
        ce = lambda z, w: -((jax.nn.log_softmax(z) * y).sum(-1) * w).sum() / jnp.maximum(w.sum(), 1e-6)
        acc = ((plain.argmax(-1) == b["label"]) * (w > 0)).sum() / (w > 0).sum()
        return ce(plain, w) + 0.5 * ce(cent, multi), acc

    @partial(jax.jit, donate_argnums=(0, 1))
    def train_step(tr, opt, base, b, lr, lr_head):
        (loss, acc), g = jax.value_and_grad(loss_fn, has_aux=True)(tr, base, b)
        gn = jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)))
        ok = jnp.isfinite(gn)
        clip = jnp.where(ok, jnp.minimum(1.0, 1.0 / (gn + 1e-6)), 0.0)
        g = jax.tree.map(lambda x: jnp.where(ok, x, 0.0) * clip, g)
        t = opt["t"] + ok
        m = jax.tree.map(lambda m, x: jnp.where(ok, 0.9 * m + 0.1 * x, m), opt["m"], g)
        v = jax.tree.map(lambda v, x: jnp.where(ok, 0.999 * v + 0.001 * x * x, v), opt["v"], g)
        c1, c2 = 1 - 0.9 ** jnp.maximum(t, 1), 1 - 0.999 ** jnp.maximum(t, 1)
        rate = {"lora": lr, "head": lr_head}
        new = {k: jax.tree.map(lambda p, m, v: p - ok * rate[k] * (m / c1 / (jnp.sqrt(v / c2) + 1e-8) + 0.01 * p), tr[k], m[k], v[k])
               for k in tr}
        return new, {"m": m, "v": v, "t": t}, loss, acc, gn

    eval_step = jax.jit(score)
    ema_step = jax.jit(lambda e, p: jax.tree.map(lambda a, b: 0.95 * a + 0.05 * b, e, p))
    put = lambda b: jax.device_put({k: v for k, v in b.items() if k != "row"}, rep)

    def evaluate(tr, split, name, seed=7):
        """Groups of 1 to 4 answers in random order, the average of two readings."""
        rows = np.flatnonzero(data.split == split)
        P_, C_ = np.zeros((len(data.label), NL)), np.zeros((len(data.label), NL))
        for rep_ in range(2):
            rng = np.random.default_rng(seed + rep_)
            for L, B, cs in data.batches(split, rng, [0.25] * 4, buckets, a.tokens, fill=True):
                b = data.batch(cs, L, B)
                p, c = [np.asarray(jax.nn.log_softmax(z)) for z in eval_step(tr, base, put(b))]
                ok, multi = b["row"] >= 0, (b["row"] >= 0).sum(1, keepdims=True) > 1
                P_[b["row"][ok]] += p[ok] / 2
                C_[b["row"][ok]] += (np.where(multi[..., None], c, p))[ok] / 2
        y, res = data.label[rows], {}
        for mix in (0.0, 0.3, 0.5):
            hit = ((1 - mix) * P_ + mix * C_)[rows].argmax(1) == y
            res[f"centered_{mix}"] = float(np.mean([hit[y == c].mean() for c in np.unique(y)]))
        res["logloss"] = float(-P_[rows, y].mean())
        log(f"EVAL {name}: {len(rows)} answers, balanced accuracy", {k: round(v, 4) for k, v in res.items()})
        np.savez(f"{a.out}/eval_{name}.npz", rows=rows, plain=P_[rows], cent=C_[rows], label=y, prompt=data.prompt[rows])
        return res

    results = {}

    def stage(tr, opt, name, split, sizes, epochs, lr, lr_head, end_h, tokens, ema=False):
        """The learning rate falls with the time used or the steps done, whichever is further, so it always finishes."""
        rng, plan = np.random.default_rng(1), []
        for _ in range(epochs):
            plan += data.batches(split, rng, sizes, buckets, tokens, fill=True)
        if a.smoke:
            plan = plan[:30]
        avg = jax.tree.map(jnp.copy, tr) if ema else None      # a real copy: train_step reuses the buffers of tr
        t1, seen, shown, saved, hist = time.time(), set(), 0, time.time(), []
        log(f"stage {name}: at most {len(plan)} steps, until hour {end_h:.1f}")
        for i, (L, B, cs) in enumerate(plan):
            if (L, B) in seen or i == 0:
                now = time.time()
            frac = max(i / len(plan), (now - t1) / max(1.0, end_h * 3600 - (t1 - T0)))
            if frac >= 1:
                log("stage stopped by the clock at step", i)
                break
            f = min(1.0, (i + 1) / 50) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
            tr, opt, loss, acc, gn = train_step(tr, opt, base, put(data.batch(cs, L, B)), jnp.float32(lr * f), jnp.float32(lr_head * f))
            if ema:
                avg = ema_step(avg, tr)
            hist.append((loss, acc, gn, L * B))
            if (L, B) not in seen:
                loss.block_until_ready()
                seen.add((L, B))
                m = devs[0].memory_stats() or {}
                log(f"  first {B} x {L} step done, peak chip memory {m.get('peak_bytes_in_use', 0) / 2**30:.1f} GiB")
            now = time.time()
            if (i + 1) % (10 if a.smoke else 50) == 0:
                h = np.array([[float(z) for z in r[:3]] + [r[3]] for r in hist])
                now = time.time()
                log(f"  {name} {i + 1}/{len(plan)} loss {h[:, 0].mean():.4f} acc {h[:, 1].mean():.4f} grad {h[:, 2].mean():.2f} "
                    f"skipped {(~np.isfinite(h[:, 2])).sum()} | {h[:, 3].sum() / (now - (shown or t1)):.0f} tok/s | {frac:.0%}")
                results.setdefault(name, []).append([i + 1, float(h[:, 0].mean()), float(h[:, 1].mean())])
                shown, hist = now, []
            if not a.smoke and now - saved > 2700:
                save_ckpt(f"{a.out}/ckpt", tr, cfg, data, a, results)
                saved = time.time()
        return (avg if ema else tr), opt

    tr, opt = stage(tr, opt, "pool", 0, [0.2, 0.25, 0.2, 0.15, 0.1, 0.1], a.pool_epochs, 1e-3 if a.smoke else 1e-4,
                    3e-3 if a.smoke else 3e-4, a.hours * 0.86, a.tokens)
    save_ckpt(f"{a.out}/ckpt", tr, cfg, data, a, results)
    results["pool_on_fresh"] = evaluate(tr, 3, "pool_fresh")
    results["pool_on_host"] = evaluate(tr, 2, "pool_host")
    save_ckpt(f"{a.out}/ckpt", tr, cfg, data, a, results)
    opt = {"m": zeros(), "v": zeros(), "t": jax.device_put(np.int32(0), rep)}
    tr, opt = stage(tr, opt, "host", 1, [0.25, 0.25, 0.2, 0.15, 0.1, 0.05], a.host_epochs, 2.5e-5, 1e-4, a.hours, a.tokens // 2, ema=True)
    results["final_on_fresh"] = evaluate(tr, 3, "final_fresh")
    results["final_on_host"] = evaluate(tr, 2, "final_host")
    save_ckpt(f"{a.out}/reader27", tr, cfg, data, a, results)
    log("DONE", json.dumps({k: v for k, v in results.items() if "_on_" in k}))


# ------------------------------------------------------------------ checkpoints
def adapter_names(cfg):
    for b in range(cfg["num_hidden_layers"] // 4):
        for j in range(4):
            part, names = ("full", LORA_FULL + LORA_MLP) if j == 3 else ("lin", LORA_LIN + LORA_MLP)
            for n in names:
                for s in "AB":
                    yield (part, f"{n}.{s}", (b,) if j == 3 else (b, j),
                           f"base_model.model.model.language_model.layers.{4 * b + j}.{n}.lora_{s}.weight")


def save_ckpt(path, tr, cfg, data, a, results):
    from safetensors.numpy import save_file
    os.makedirs(path, exist_ok=True)
    t = jax.device_get(tr)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(t)), "non-finite weights"
    save_file({name: np.ascontiguousarray(t["lora"][p][k][i]) for p, k, i, name in adapter_names(cfg)}, f"{path}/adapter.tmp")
    save_file(dict(t["head"]), f"{path}/heads.tmp")
    os.replace(f"{path}/adapter.tmp", f"{path}/adapter_model.safetensors")
    os.replace(f"{path}/heads.tmp", f"{path}/heads.safetensors")
    nb = cfg["num_hidden_layers"] // 4
    json.dump(dict(labels=data.labels, r=a.rank, lora_alpha=2 * a.rank, header=data.header, eos=data.eos, max_k=K, max_answer=480,
                   tap_layers=[4 * (b + 1) for b in tap_blocks(nb)] + [4 * nb], base_model="Qwen/Qwen3.8-27B", results=results,
                   data=data.meta.get("counts")), open(f"{path}/meta.json", "w"), indent=1)
    log("saved", path)


def load_ckpt(path, tr):
    from safetensors.numpy import load_file
    st, hd = load_file(f"{path}/adapter_model.safetensors"), load_file(f"{path}/heads.safetensors")
    nb = len(next(iter(tr["lora"]["full"].values())))
    for p, k, i, name in adapter_names({"num_hidden_layers": 4 * nb}):
        tr["lora"][p][k][i] = st[name]
    return {"lora": tr["lora"], "head": {k: hd[k] for k in tr["head"]}}


if __name__ == "__main__":
    main()
