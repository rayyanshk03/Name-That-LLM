"""Name That LLM: CPU baseline (character + word TF-IDF, linear classifier).

  python src/baseline.py cv        grouped 5-fold score, train.csv only
  python src/baseline.py cv-pool   same folds, with Open Pool rows added to training
  python src/baseline.py submit    train on everything, write submission.parquet

The same file runs on Kaggle: folders are found automatically.
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]
SEED = 42
POOL_PER_LABEL = int(os.environ.get("POOL_PER_LABEL", 4000))
POOL_WEIGHT = float(os.environ.get("POOL_WEIGHT", 0.85))
KAGGLE = Path("/kaggle/input")
HERE = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path(".")
DATA = Path(os.environ.get("NTL_DATA", HERE / "data"))


def locate(name, required=True):
    """Find a file under /kaggle/input when on Kaggle, else under data/."""
    root = KAGGLE if KAGGLE.exists() else DATA
    # Official competition files come first if another attached dataset reuses the name.
    hits = sorted(root.rglob(name), key=lambda p: ("competitions" not in p.parts, str(p))) if root.exists() else []
    if hits:
        return hits[0]
    if required:
        raise FileNotFoundError(f"{name} not found under {root}")
    return None


def style_features(texts):
    """Punctuation and rhythm counts per 100 words. No topic words."""
    marks = ["—", "–", "-", ";", ":", ",", "(", '"', "“", "’", "'", "*", "`", "$", "\\", "?", "!", "\n", "…"]
    rows = []
    for t in texts:
        words = max(len(t.split()), 1)
        sents = [s for s in re.split(r"(?<=[.!?])\s+", t) if s]
        lens = np.array([len(s.split()) for s in sents] or [0])
        rows.append([100 * t.count(m) / words for m in marks]
                    + [lens.mean(), lens.std(), lens.max(), len(t) / words, len(set(t.lower().split())) / words])
    return np.asarray(rows, dtype=np.float32)


class Features:
    def __init__(self):
        # Case and punctuation are kept: they carry much of the signal.
        self.vecs = [
            TfidfVectorizer(analyzer="char", ngram_range=(1, 5), max_features=300_000, min_df=2,
                            sublinear_tf=True, lowercase=False, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=200_000, min_df=2,
                            sublinear_tf=True, lowercase=False, dtype=np.float32,
                            token_pattern=r"(?u)\b\w+\b|[^\w\s]"),
        ]

    def _join(self, parts, texts):
        s = np.clip((style_features(texts) - self.mu) / self.sd, -4, 4) * 0.05
        return hstack(parts + [csr_matrix(s)], format="csr", dtype=np.float32)

    def fit_transform(self, texts):
        s = style_features(texts)
        self.mu, self.sd = s.mean(0), s.std(0) + 1e-6
        return self._join([v.fit_transform(texts) for v in self.vecs], texts)

    def transform(self, texts):
        return self._join([v.transform(texts) for v in self.vecs], texts)


def fit(X, y, w):
    # alpha follows the usual 1/(C*n) scaling, so it suits both small and pooled training sets.
    alpha = 1.0 / (10 * X.shape[0])
    clf = SGDClassifier(loss="modified_huber", alpha=max(alpha, 3e-6), max_iter=40, tol=1e-4,
                        class_weight="balanced", average=True, random_state=SEED, n_jobs=4)
    return clf.fit(X, y, sample_weight=w)


def load_train():
    df = pd.read_csv(locate("train.csv"))
    unknown = set(df["model"]) - set(LABELS)
    assert not unknown, f"unexpected labels: {unknown}"
    return df


def norm(t):
    return re.sub(r"\W+", " ", t.lower()).strip()


def load_pool(train):
    """Class-balanced Open Pool sample, without copies of the official passages."""
    path = locate("ntl_open_pool.parquet")
    pool = pd.read_parquet(path, columns=["text", "model", "n_words", "w"])
    pool = pool[pool["model"].isin(LABELS) & pool["n_words"].between(40, 250) & (pool["w"] > 0)]
    pool = pool.assign(key=pool["text"].map(norm)).drop_duplicates("key")
    pool = pool[~pool["key"].isin(set(train["text"].map(norm)))]
    parts = [g.sample(min(POOL_PER_LABEL, len(g)), weights=g["w"], random_state=SEED)
             for _, g in pool.groupby("model")]
    return pd.concat(parts, ignore_index=True)[["text", "model"]]


def cross_validate(use_pool):
    tr = load_train()
    pool = load_pool(tr) if use_pool else None
    y, pred = tr["model"].to_numpy(), np.empty(len(tr), dtype=object)
    # All 18 models answer the same prompt, so a prompt must stay in one fold.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (a, b) in enumerate(cv.split(tr, y, groups=tr["prompt_id"])):
        assert not set(tr["prompt_id"].iloc[a]) & set(tr["prompt_id"].iloc[b])
        t0 = time.time()
        texts, labels, w = list(tr["text"].iloc[a]), list(y[a]), np.ones(len(a))
        if pool is not None:
            texts += list(pool["text"])
            labels += list(pool["model"])
            w = np.r_[w, np.full(len(pool), POOL_WEIGHT)]
        f = Features()
        clf = fit(f.fit_transform(texts), np.array(labels), w)
        pred[b] = clf.predict(f.transform(list(tr["text"].iloc[b])))
        print(f"fold {k}: {balanced_accuracy_score(y[b], pred[b]):.4f}  ({time.time() - t0:.0f}s)", flush=True)
    print(f"grouped CV balanced accuracy: {balanced_accuracy_score(y, pred):.4f}")
    recall = pd.Series(pred == y).groupby(y).mean().sort_values()
    print("\nrecall per model\n" + recall.round(3).to_string())
    return pred


def submit():
    tr, te = load_train(), pd.read_csv(locate("test.csv"))
    texts, labels, w = list(tr["text"]), list(tr["model"]), np.ones(len(tr))
    if locate("ntl_open_pool.parquet", required=False):
        pool = load_pool(tr)
        texts += list(pool["text"])
        labels += list(pool["model"])
        w = np.r_[w, np.full(len(pool), POOL_WEIGHT)]
    print(f"training on {len(texts)} passages")
    f = Features()
    clf = fit(f.fit_transform(texts), np.array(labels), w)
    sub = pd.DataFrame({"id": te["id"], "model": clf.predict(f.transform(list(te["text"].fillna(""))))})
    assert sub["id"].is_unique and sub.notna().all().all() and set(sub["model"]) <= set(LABELS)
    sub.to_parquet("submission.parquet", index=False)
    print(f"wrote submission.parquet with {len(sub)} rows")


if __name__ == "__main__":
    mode = "submit" if KAGGLE.exists() else (sys.argv[1] if len(sys.argv) > 1 else "cv")
    {"cv": lambda: cross_validate(False), "cv-pool": lambda: cross_validate(True), "submit": submit}[mode]()
