"""Does our 27B reader add anything to the four public readers? Test on Aryan Awasthi's fresh passages (ntl-frozen-features), 2 x T4.

Everything that could be tuned is fixed before looking at those passages:
  reading  the groups given in `read_together`, in two random orders, averaged
  head     half plain, half centred: the best mix on our own pool hold-out
  weight   0.4 next to four readers at 1, the default of the dataset's page. 0.2 and 1.0 are shown, not chosen from.
First the 4-bit copy must repeat our TPU score on the official hold-out (0.70 to 0.72), otherwise the run stops.

  python fresh27.py --base DIR --reader DIR --data DIR --bank DIR --pool FILE --out DIR
"""
import argparse, copy, json, os, re, sys, time

import numpy as np
import pandas as pd

T0 = time.time()
FOUR = dict(phi4=1, q14=1, mistral=1, gemma=1)
MIX = 0.5


def log(*a):
    print(f"[{(time.time() - T0) / 60:6.1f}m]", *a, flush=True)


def norm(t):
    return re.sub(r"\W+", " ", str(t).lower()).strip()


def log_softmax(z):
    z = np.asarray(z, np.float64)
    z = z - z.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


def read(reader, ids, groups, seed=7, tokens=4096, name=""):
    """Log-probabilities (texts, 18): every group read in two random orders."""
    P, seen, t, shown = np.zeros((len(ids), 18)), np.zeros(len(ids), int), time.time(), time.time()
    jobs = [g[np.random.default_rng([seed + r, i]).permutation(len(g))] for r in range(2) for i, g in enumerate(groups)]
    size = np.array([sum(min(len(ids[j]), 480) + 1 for j in g) + 16 for g in jobs])
    order, i = np.argsort(-size, kind="stable"), 0
    while i < len(order):
        b = order[i:i + max(1, min(16, tokens // size[order[i]]))]
        for g, (plain, cent) in zip([jobs[j] for j in b], reader([[ids[k] for k in jobs[j]] for j in b])):
            p, c = log_softmax(plain.numpy()), log_softmax(cent.numpy())
            P[g] += ((1 - MIX) * p + MIX * c if len(g) > 1 else p) / 2
            seen[g] += 1
        i += len(b)
        if time.time() - shown > 120:
            shown = time.time()
            log(f"  {name} {i}/{len(order)} groups, {size[order[:i]].sum() / (shown - t):.0f} tokens/s")
    assert (seen == 2).all() and np.isfinite(P).all()
    return P


def split_groups(key, rng=None):
    """Row numbers per key; with rng, each is cut into random groups of 1 to 4."""
    out = []
    for g in pd.Series(np.arange(len(key))).groupby(np.asarray(key), sort=False):
        g = g[1].to_numpy()
        if rng is None:
            out.append(g)
            continue
        g, i = g[rng.permutation(len(g))], 0
        while i < len(g):
            k = int(rng.integers(1, 5))
            out.append(g[i:i + k])
            i += k
    return out


def balanced(z, y):
    return float(np.mean([(z[y == c].argmax(1) == c).mean() for c in np.unique(y)]))


def keep_rows(bank, keep):
    b = copy.copy(bank)
    b.rows, b.y, b.lp = bank.rows[keep].reset_index(drop=True), bank.y[keep], {k: v[keep] for k, v in bank.lp.items()}
    b.g, b.present = np.unique(bank.g[keep], return_inverse=True)[1], np.isin(bank.labels, b.rows.model)
    return b


def report(Bank, folder, part, P, labels, pool):
    bank = Bank(folder, part=part)
    bank.add("mine", P[:, [labels.index(l) for l in bank.labels]])
    text = bank.rows.text.map(norm).isin(pool["text"]).to_numpy()
    prompt = bank.rows.prompt.map(norm).isin(pool["prompt"]).to_numpy()
    log(f"== {part}: {len(text)} passages; text also in the Open Pool {text.mean():.1%}, prompt also there {prompt.mean():.1%}")
    out = {}
    for name, keep in dict(all=np.ones(len(text), bool), no_shared_text=~text, no_shared_text_or_prompt=~(text | prompt)).items():
        if keep.sum() < 200:
            log(f"   {name}: only {keep.sum()} passages left, not scored")
            continue
        for fair in (True, False):
            b = keep_rows(bank, keep)
            b.fair = fair
            alone = {k: round(b.score({k: 1}), 4) for k in b.lp}
            res = {f"weight_{w}": b.compare(FOUR, dict(FOUR, mine=w)) for w in (0.4, 0.2, 1.0)}
            out[f"{name}_{'fair' if fair else 'all18'}"] = dict(passages=int(keep.sum()), alone=alone, **res)
            log(f"   {name}, {'only models that occur' if fair else 'all 18 models'}, {keep.sum()} passages | alone {alone}")
            for k, v in res.items():
                log(f"      four + mine {k}: {v}")
    b = bank
    four, both = b.pick(FOUR), b.pick(dict(FOUR, mine=0.4))
    for c in np.unique(b.y):
        r = b.y == c
        log(f"      {b.labels[c]:24s} four {(four[r] == c).mean():.3f}  four+mine {(both[r] == c).mean():.3f}  mine {(b.lp['mine'][r].argmax(1) == c).mean():.3f}")
    return out


def stage(base, work="/kaggle/temp/base27"):
    """Copy the weights to the local disk, four files at a time: reading them piecewise from /kaggle/input takes hours."""
    import shutil
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(work, exist_ok=True)
    files = [f for f in sorted(os.listdir(base)) if os.path.isfile(f"{base}/{f}")]
    need, free = sum(os.path.getsize(f"{base}/{f}") for f in files), shutil.disk_usage(work).free
    log(f"copying {need / 2**30:.0f} GB, {free / 2**30:.0f} GB free")
    assert free > need + 2**30, "not enough local disk for the weights"
    t, done = time.time(), 0
    with ThreadPoolExecutor(4) as ex:
        for f in ex.map(lambda f: shutil.copyfile(f"{base}/{f}", f"{work}/{f}"), files):
            done += os.path.getsize(f)
            if f.endswith(".safetensors"):
                log(f"  {done / 2**30:.0f} GB copied, {done / 2**20 / (time.time() - t):.0f} MB/s")
    return work


def load_model(base):
    """The language part of Qwen3.8-27B, quantised to 4 bits while loading, split over two T4s."""
    import torch
    from transformers import AutoConfig, AutoModel, BitsAndBytesConfig
    cfg = AutoConfig.from_pretrained(base)
    n = cfg.text_config.num_hidden_layers
    place = {"visual": 1, "language_model.embed_tokens": 0, "language_model.rotary_emb": 0, "language_model.norm": 1}
    place.update({f"language_model.layers.{i}": int(i >= n // 2 - 2) for i in range(n)})
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16, llm_int8_skip_modules=["visual"])
    m, info = AutoModel.from_pretrained(base, config=cfg, quantization_config=q, device_map=place, dtype=torch.float16,
                                        attn_implementation="sdpa", output_loading_info=True)
    missing = [k for k in info["missing_keys"] if "language_model" in k]
    assert not missing and m.is_loaded_in_4bit, missing[:5]
    lm = m.language_model
    del m.visual
    torch.cuda.empty_cache()
    log("model ready, GPU memory", [round(torch.cuda.memory_allocated(d) / 2**30, 1) for d in range(torch.cuda.device_count())])
    return lm


def open_pool(file):
    """Normalised texts and prompts of the Open Pool. The pool itself holds only prompt codes, the words are in prompts.parquet."""
    text = pd.read_parquet(file, columns=["text"]).text
    prompt = pd.read_parquet(os.path.join(os.path.dirname(file), "prompts.parquet")).prompt_text
    pool = dict(text=set(text.map(norm)) - {""}, prompt=set(prompt.dropna().map(norm)) - {""})
    log("Open Pool texts", len(pool["text"]), "prompts", len(pool["prompt"]))
    return pool


def main():
    ap = argparse.ArgumentParser()
    for k in ("bank", "pool", "out"):
        ap.add_argument("--" + k, required=True)
    for k in ("base", "reader", "data", "saved"):       # saved: folder with fresh27_*.npz, then only the scoring is repeated (CPU)
        ap.add_argument("--" + k)
    a = ap.parse_args()
    sys.path.insert(0, a.bank)
    from scorer import Bank
    pool, out = open_pool(a.pool), {}
    if not a.saved:
        from transformers import AutoTokenizer
        from infer27 import Reader27
        a.base = stage(a.base)
        reader = Reader27(load_model(a.base), a.reader)
        labels, tok = reader.meta["labels"], AutoTokenizer.from_pretrained(a.base)
        z = np.load(f"{a.data}/tokens.npz")
        rows = np.flatnonzero(z["split"] == 2)
        P = read(reader, [z["tok"][z["off"][i]:z["off"][i + 1]].tolist() for i in rows],
                 split_groups(z["prompt"][rows], np.random.default_rng(7)), name="official hold-out")
        out["official_holdout"] = acc = balanced(P, z["label"][rows])
        log(f"CHECK official hold-out, {len(rows)} answers: balanced accuracy {acc:.4f} in 4 bits (TPU: 0.702 plain to about 0.715)")
        assert acc > 0.68, "the 4-bit copy does not repeat the TPU score"
    for part, file in (("new", "new_passages.csv"), ("outside", "outside_passages.csv")):
        d = pd.read_csv(f"{a.bank}/{file}")
        if a.saved:
            z = np.load(f"{a.saved}/fresh27_{part}.npz")
            P, labels = z["logp"], z["labels"].tolist()
            assert (z["id"] == d.id.to_numpy(str)).all()
        else:
            P = read(reader, tok(d.text.str.strip().tolist(), add_special_tokens=False)["input_ids"], split_groups(d.read_together), name=part)
            np.savez(f"{a.out}/fresh27_{part}.npz", id=d.id.to_numpy(str), logp=P, labels=np.array(labels))
        out[part] = report(Bank, a.bank, part, P, labels, pool)
        json.dump(out, open(f"{a.out}/fresh27.json", "w"), indent=1)
    log("DONE")


if __name__ == "__main__":
    main()
