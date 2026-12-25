"""Idea 3: how well can passages be matched back to their prompt, when prompt_id is hidden?

Builds test-like samples (every prompt keeps 1 to 4 answers), groups them, and compares with the truth.
The settings are chosen on half of the prompts and scored on the other half.
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import json

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import baseline as B

src = "".join(next(c for c in json.load(open(B.HERE / "build/combined.ipynb"))["cells"]
                   if "%%writefile prompt_groups.py" in "".join(c["source"]))["source"]).split("\n", 1)[1]
exec(src)  # capped_agglo: the public notebooks' own grouping function
tr = B.load_train()
prompts = tr.prompt_id.unique()


def similarity(texts, kind):
    if kind == "tfidf":
        X = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=2, max_df=0.05).fit_transform(texts)
        return (X @ X.T).toarray()
    E = emb[kind]
    return E @ E.T


def scores(groups, truth):
    a, b = np.triu_indices(len(truth), 1)
    same, said = truth[a] == truth[b], groups[a] == groups[b]
    p, r = same[said].mean() if said.any() else 0, said[same].mean()
    exact = np.mean([set(np.flatnonzero(groups == groups[i])) == set(np.flatnonzero(truth == truth[i])) for i in range(len(truth))])
    return p, r, 2 * p * r / max(p + r, 1e-9), exact


def sample(which, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for p in which:
        rows = np.flatnonzero(tr.prompt_id == p)
        keep += list(rng.choice(rows, rng.integers(1, 5), replace=False))
    return np.array(keep)


from sentence_transformers import SentenceTransformer
emb = {}
for name, key, pre in (("sentence-transformers/all-MiniLM-L6-v2", "minilm", ""), ("nomic-ai/nomic-embed-text-v1.5", "nomic", "clustering: ")):
    try:
        m = SentenceTransformer(name, trust_remote_code=False)
        emb[key] = m.encode([pre + t for t in tr.text], normalize_embeddings=True, batch_size=32, show_progress_bar=False)
    except Exception as e:
        print("skip", name, repr(e)[:160])
full = dict(emb)
order = np.random.default_rng(0).permutation(prompts)
tune, test = order[:75], order[75:]
grid = np.r_[np.arange(0.04, 0.3, 0.02), np.arange(0.3, 0.92, 0.04)]


def evaluate(which, seeds, kind, thr):
    out = []
    for s in seeds:
        k = sample(which, s)
        if kind == "tfidf+emb":
            best = max(full, key=lambda n: n == "nomic")
            S = 0.5 * similarity(tr.text.iloc[k].tolist(), "tfidf") + 0.5 * full[best][k] @ full[best][k].T
        elif kind == "tfidf":
            S = similarity(tr.text.iloc[k].tolist(), kind)
        else:
            S = full[kind][k] @ full[kind][k].T
        out.append(scores(np.asarray(capped_agglo(S, 18, thr)), tr.prompt_id.to_numpy()[k]))
    return np.mean(out, 0)


print("prompts: 75 to choose settings, 75 to score, 1-4 answers each, 5 random draws")
base = evaluate(test, range(5), "tfidf", 0.15)
print(f"{'tfidf, public setting':24s} thr 0.15  precision {base[0]:.3f} recall {base[1]:.3f} F1 {base[2]:.3f} exact group {base[3]:.3f}")
for kind in ["tfidf", *full, "tfidf+emb"]:
    thr = max(grid, key=lambda t: evaluate(tune, range(3), kind, t)[2])
    r = evaluate(test, range(5), kind, thr)
    print(f"{kind:24s} thr {thr:.2f}  precision {r[0]:.3f} recall {r[1]:.3f} F1 {r[2]:.3f} exact group {r[3]:.3f}", flush=True)
