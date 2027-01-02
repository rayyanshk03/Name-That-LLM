"""Build a labelled stand-in for the hidden test: about 4,000 passages, 18 authors, 1 to 4 answers per request.

16 authors come from Aryan's newer public passages (made after the readers were trained). The authors missing
there are filled from train.csv; those rows were seen in training, so their accuracy must be reported apart.
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd


def pick(rows, per_class, cap, rng, taken):
    """Take per_class rows of every author, at most cap answers per request."""
    left = {m: per_class for m in sorted(rows.model.unique())}
    out = []
    for i in rng.permutation(len(rows)):
        r = rows.iloc[i]
        if left[r.model] > 0 and taken.get(r.prompt_key, 0) < cap:
            left[r.model] -= 1
            taken[r.prompt_key] = taken.get(r.prompt_key, 0) + 1
            out.append(i)
    return rows.iloc[out], left


def build(train, outside, new, per_class=250, cap=4, seed=2027):
    rng = np.random.default_rng(seed)
    labels = sorted(train.model.unique())
    fresh = pd.concat([outside.assign(src="outside"), new.assign(src="new")], ignore_index=True)
    fresh["prompt_key"] = fresh.src + "_" + fresh.prompt_id.astype(str)
    fresh = fresh[fresh.model.isin(labels)]
    missing = [m for m in labels if m not in set(fresh.model)]
    tr = train[train.model.isin(missing)].assign(src="train")
    tr["prompt_key"] = "train_" + tr.prompt_id.astype(str)
    taken = {}
    a, la = pick(fresh.reset_index(drop=True), per_class, cap, rng, taken)
    b, lb = pick(tr.reset_index(drop=True), per_class, cap, rng, taken)
    out = pd.concat([a, b], ignore_index=True)
    out = out.rename(columns={"id": "old_id"})
    out["id"] = [hashlib.blake2s(f"{s}|{i}".encode(), digest_size=6).hexdigest() for s, i in zip(out.src, out.old_id)]
    out = out.sort_values("id").reset_index(drop=True)
    assert out.id.is_unique and not set(out.id) & set(train.id.astype(str))
    assert out.text.notna().all() and out.groupby("prompt_key").size().max() <= cap
    short = {m: n for d in (la, lb) for m, n in d.items() if n}
    return out[["id", "old_id", "src", "prompt_key", "model", "text"]], missing, short


if __name__ == "__main__":
    comp = next(p for p in map(Path, ("/kaggle/input/competitions/name-that-llm", "/kaggle/input/name-that-llm"))
                if (p / "train.csv").is_file())
    bank = next(Path("/kaggle/input").rglob("outside_passages.csv")).parent
    full, missing, short = build(pd.read_csv(comp / "train.csv", dtype={"id": str}),
                                 pd.read_csv(bank / "outside_passages.csv"), pd.read_csv(bank / "new_passages.csv"))
    dest = Path("/kaggle/temp/fulltest")
    dest.mkdir(parents=True, exist_ok=True)
    full[["id", "text"]].to_csv(dest / "test.csv", index=False)
    if not (dest / "train.csv").exists():
        os.symlink(comp / "train.csv", dest / "train.csv")
    full.drop(columns="text").to_csv("/kaggle/working/fulltest_truth.csv", index=False)
    print("full-length test", len(full), "rows,", full.prompt_key.nunique(), "requests, from train:", missing, "short:", short, flush=True)
