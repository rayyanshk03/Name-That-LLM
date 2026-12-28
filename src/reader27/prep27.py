"""Clean the public Open Pool, keep official prompts apart, tokenise. Output: tokens.npz and data_meta.json.

Splits: 0 pool training, 1 official training (120 prompts), 2 official hold-out (30 prompts), 3 pool hold-out.
The hold-outs are never trained on, so the scores and any later blend weights stay honest.
"""
import json, os, re, sys

import numpy as np
import pandas as pd

LABELS = ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview", "gemini-3.6-flash",
          "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5",
          "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3"]
HEADER = "Answers to one prompt, each written by an AI model:\n\n"
MARKDOWN = re.compile(r"^\s*(?:#|[-*+] |\d+[.)] |>|```)|\*\*|__|\]\(", re.M)


def norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def clean(pool, train, cap=14000, fresh_prompts=300, sim=0.3, seed=0, log=print):
    """Filtered pool rows with columns text, label, weight, prompt, split, and a count after every filter."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    n = {"pool rows": len(pool)}
    d = pool[pool.model.isin(LABELS)].copy()
    n["known label"] = len(d)
    # The hosts said the Kaggle Benchmarks quota is not meant for generating data, so those rows stay out.
    flag = [c for c in d.columns if re.search(r"kb_?proxy|kaggle_?bench", c.lower())]
    assert flag, f"no Kaggle Benchmarks flag among {list(d.columns)}"
    bad = np.zeros(len(d), bool)
    for c in flag:
        v = d[c]
        bad |= (v.fillna(False).astype(bool) if v.dtype != object else v.astype(str).str.lower().isin(["true", "1", "yes"])).to_numpy()
    bad |= d.source_dataset.astype(str).str.contains(r"kaggle-benchmarks|kb-proxy", case=False).to_numpy()
    log("Kaggle Benchmarks flags", flag, "rows", int(bad.sum()))
    d = d[~bad]
    n["not from Kaggle Benchmarks"] = len(d)
    # Flags set by the pool's author: possibly served by another model than its label says.
    if "flag_gemini37_routing_risk" in d.columns:
        d = d[~d.flag_gemini37_routing_risk.astype(bool)]
        n["no routing risk"] = len(d)
    d["text"] = d.text.astype(str).str.strip()
    words = d.text.str.split().str.len()
    d = d[(words >= 30) & (words <= 300) & ~d.text.str.contains("\n") & ~d.text.str.contains(MARKDOWN)]
    n["one plain paragraph, 30-300 words"] = len(d)
    key = d.text.map(norm)
    d = d[~key.duplicated() & ~key.isin(set(train.text.map(norm)))]
    n["no duplicates, not in train.csv"] = len(d)
    p = d.prompt_canon.where(d.prompt_canon.notna() & (d.prompt_canon.astype(str).str.strip() != ""))
    d["prompt"] = np.where(p.notna(), "p:" + p.astype(str), "row:" + pd.Series(np.arange(len(d)), d.index).astype(str))
    # A pool prompt that looks like an official one would leak the hold-out: drop the whole prompt.
    vec = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, dtype=np.float32).fit(train.text)
    A, B = vec.transform(d.text), vec.transform(train.text).T.tocsr()
    top = np.concatenate([np.asarray((A[i:i + 4000] @ B).max(1).todense()).ravel() for i in range(0, A.shape[0], 4000)])
    near = top >= sim
    for c in ("flag_near_train_prompt", "flag_train_prompt_regen"):
        if c in d.columns:
            log(c, int(d[c].sum()))
            near |= d[c].astype(bool).to_numpy()
    d = d[~d.prompt.isin(set(d.prompt[near]))]
    n["prompt not close to an official one"] = len(d)

    w = pd.to_numeric(d["w"], errors="coerce") if "w" in d.columns else pd.Series(1.0, d.index)
    d["weight"] = (w / w[w > 0].median()).clip(0.3, 3).fillna(1.0)
    rng = np.random.default_rng(seed)
    size = d.groupby("prompt").model.nunique()
    many = size.index[size >= 6].to_numpy()
    fresh = set(rng.choice(many, min(fresh_prompts, len(many) // 5), replace=False)) if len(many) else set()
    f = d[d.prompt.isin(fresh)].assign(split=3)
    d = d[~d.prompt.isin(fresh)]
    # Shuffle prompts, those with several answers first, and stop taking a label at its cap.
    order = pd.Series(rng.random(d.prompt.nunique()), d.prompt.unique()) + (size.reindex(d.prompt.unique()) < 2) * 1.0
    d = d.assign(o=d.prompt.map(order)).sort_values(["o", "prompt"], kind="stable")
    d = d[d.groupby("model").cumcount() < cap].drop(columns="o").assign(split=0)
    n["training rows after the cap"], n["pool hold-out rows"] = len(d), len(f)
    d["weight"] *= d.model.map(len(d) / d.model.nunique() / d.model.value_counts())       # equal classes
    return pd.concat([d, f])[["text", "model", "weight", "prompt", "split"]], n


def host(train, seed=0, hold=30):
    ids = np.random.default_rng(seed).permutation(np.sort(train.prompt_id.unique()))
    out = set(ids[:hold])
    return pd.DataFrame(dict(text=train.text.astype(str).str.strip(), model=train.model, weight=1.0,
                             prompt="host:" + train.prompt_id.astype(str), split=np.where(train.prompt_id.isin(out), 2, 1)))


def save(df, tok, eos, counts, out):
    os.makedirs(out, exist_ok=True)
    ids = []
    for i in range(0, len(df), 5000):
        ids += tok(df.text.iloc[i:i + 5000].tolist(), add_special_tokens=False)["input_ids"]
    assert min(map(len, ids)) > 0 and not any(eos in x for x in ids[:5000])
    np.savez(f"{out}/tokens.npz", tok=np.concatenate([np.array(x, np.int32) for x in ids]),
             off=np.cumsum([0] + [len(x) for x in ids]), label=df.model.map({l: i for i, l in enumerate(LABELS)}).to_numpy(np.int32),
             weight=df.weight.to_numpy(np.float32), prompt=pd.factorize(df.prompt)[0], split=df.split.to_numpy(np.int32))
    json.dump(dict(labels=LABELS, header=tok(HEADER, add_special_tokens=False)["input_ids"], eos=eos, counts=counts),
              open(f"{out}/data_meta.json", "w"), indent=1)


def main(pool_file, train_file, tokenizer_dir, out):
    from transformers import AutoTokenizer
    pool, train = pd.read_parquet(pool_file), pd.read_csv(train_file)
    print("pool columns", {c: str(t) for c, t in pool.dtypes.items()}, flush=True)
    d, n = clean(pool, train)
    df = pd.concat([d, host(train)], ignore_index=True)
    for k, v in n.items():
        print(f"{v:>8}  {k}")
    print(pd.crosstab(df.model, df.split))
    s = df[df.split == 0].groupby("prompt").size()
    print("training prompts", len(s), "| answers in prompts with 2+:", int(s[s > 1].sum()))
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    save(df, tok, 248044, n, out)
    held = set(df.prompt[df.split >= 2])
    assert not held & set(df.prompt[df.split < 2]), "a hold-out prompt is also in training"


if __name__ == "__main__":
    main(*sys.argv[1:])
