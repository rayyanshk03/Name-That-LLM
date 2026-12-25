"""Quick screen of ideas 1, 2 and 4 on unseen prompts, using our small CPU models only.

The public readers were trained on all of train.csv, so they can't be scored fairly here.
A gain on this weak base is a hint that an idea is worth GPU time, not a forecast for the board.
"""
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.special import log_softmax, softmax
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

import baseline as B

warnings.filterwarnings("ignore")
tr = B.load_train()
L = np.array(sorted(B.LABELS))
y = pd.Index(L).get_indexer(tr.model)
g = tr.prompt_id.to_numpy()
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=B.SEED).split(tr, y, groups=g))
fold = np.zeros(len(tr), int)
for k, (_, b) in enumerate(folds):
    fold[b] = k
cache = B.DATA / "oof_screen.npz"
fp = pd.read_parquet(B.DATA / "fingerprint_Qwen2.5-0.5B-Instruct.parquet")
assert fp.id.tolist() == tr.id.astype(str).tolist()
F = fp.drop(columns="id")
F = F.fillna(F.median()).to_numpy()
S = B.style_features(list(tr.text))
PAIRS = [("gemini-3.7-flash", "gemini-3.8-flash"), ("glm-5.3", "glm-5.3-flash"), ("claude-opus-4-6", "claude-opus-4-8"),
         ("gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra"), ("claude-fable-5", "glm-5.3", "glm-5.3-flash")]

if cache.exists():
    z = np.load(cache)
    oof, spec = {k: z[k] for k in ("char", "word", "style", "finger")}, {i: z[f"spec{i}"] for i in range(len(PAIRS))}
else:
    oof = {k: np.zeros((len(tr), 18)) for k in ("char", "word", "style", "finger")}
    spec = {i: np.zeros((len(tr), len(p))) for i, p in enumerate(PAIRS)}
    for k, (a, b) in enumerate(folds):
        f = B.Features()
        ta, tb = list(tr.text.iloc[a]), list(tr.text.iloc[b])
        for v, name in zip(f.vecs, ("char", "word")):
            Xa, Xb = v.fit_transform(ta), v.transform(tb)
            oof[name][b] = log_softmax(2 * LinearSVC(C=0.5).fit(Xa, y[a]).decision_function(Xb), axis=1)
            if name == "word":
                for i, p in enumerate(PAIRS):
                    ids = [int(np.flatnonzero(L == q)[0]) for q in p]
                    m = np.isin(y[a], ids)
                    c = LogisticRegression(C=10, max_iter=500).fit(Xa[m], y[a][m])
                    spec[i][b] = c.predict_proba(Xb)[:, [list(c.classes_).index(j) for j in ids]]
        for name, X in (("style", S), ("finger", F)):
            c = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(X[a], y[a])
            oof[name][b] = np.log(c.predict_proba(X[b]) + 1e-9)
        print("fold", k, flush=True)
    np.savez(cache, **oof, **{f"spec{i}": v for i, v in spec.items()})


def report(name, pred, ref=None):
    line = f"{name:38s} {bacc(y, pred):.4f}"
    if ref is not None:
        up = [bacc(y[fold == k], pred[fold == k]) - bacc(y[fold == k], ref[fold == k]) for k in range(5)]
        rng, u, idx = np.random.default_rng(0), np.unique(g), {p: np.flatnonzero(g == p) for p in np.unique(g)}
        d = [(lambda r: (pred[r] == y[r]).mean() - (ref[r] == y[r]).mean())(np.concatenate([idx[p] for p in rng.choice(u, len(u))])) for _ in range(1000)]
        line += f"  change {bacc(y, pred) - bacc(y, ref):+.4f}  95% range {np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f}  folds up {sum(v > 0 for v in up)}/5"
    print(line, flush=True)
    return pred


for n in oof:
    report(n + " alone", oof[n].argmax(1))


def fixed(names):
    """Weights chosen on four folds, scored on the fifth."""
    out, rng = np.zeros((len(tr), 18)), np.random.default_rng(0)
    W = np.vstack([np.eye(len(names)), rng.dirichlet(np.ones(len(names)), 150)])
    for k in range(5):
        a, b = fold != k, fold == k
        w = max(W, key=lambda w: bacc(y[a], sum(i * oof[n][a] for i, n in zip(w, names)).argmax(1)))
        out[b] = sum(i * oof[n][b] for i, n in zip(w, names))
    return out


equal = sum(oof[n] for n in ("char", "word", "style")) / 3
report("equal blend (char, word, style)", equal.argmax(1))
base = fixed(["char", "word", "style"])
ref = report("fixed weights (char, word, style)", base.argmax(1))
print("\nIdea 2: add the fingerprint model")
withfp = fixed(["char", "word", "style", "finger"])
report("fixed weights + fingerprint", withfp.argmax(1), ref)
d = oof["char"].argmax(1) != oof["word"].argmax(1)
print(f"  where char and word disagree ({d.mean():.0%} of rows): base {np.mean(ref[d] == y[d]):.3f}, fingerprint alone {np.mean(oof['finger'].argmax(1)[d] == y[d]):.3f}")

print("\nIdea 1: adaptive weights (second model on held-out predictions)")
ref2, P = withfp.argmax(1), [softmax(v, axis=1) for v in oof.values()]
words = tr.text.str.split().str.len().to_numpy()
meta = [np.log(words), [t.count("`") + t.count("$") for t in tr.text]]
for p in P:
    s = np.sort(p, 1)
    meta += [-(p * np.log(p + 1e-9)).sum(1), s[:, -1] - s[:, -2]]
meta = np.column_stack(meta)
for name, make in (("logistic", lambda: make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.02, max_iter=1000))),
                   ("shallow trees", lambda: LGBMClassifier(n_estimators=120, max_depth=3, learning_rate=0.05, min_child_samples=40,
                                                            colsample_bytree=0.5, n_jobs=4, verbose=-1))):
    X, pred = np.column_stack([*oof.values(), meta]), np.zeros(len(tr), int)
    for k in range(5):
        pred[fold == k] = make().fit(X[fold != k], y[fold != k]).predict(X[fold == k])
    report("adaptive, " + name, pred, ref2)

print("\nIdea 4: specialists for look-alike models (share chosen on the other folds)")
out = withfp.copy()
for i, p in enumerate(PAIRS):
    ids = [int(np.flatnonzero(L == q)[0]) for q in p]

    def mixed(z, lam):
        z = log_softmax(z, axis=1)
        mass = np.logaddexp.reduce(z[:, ids], 1, keepdims=True)
        new = log_softmax((1 - lam) * (z[:, ids] - mass) + lam * np.log(spec[i] + 1e-9), axis=1)
        z[:, ids] = mass + new
        return z

    one = withfp.copy()
    for k in range(5):
        a, b = fold != k, fold == k
        lam = max((0, 0.25, 0.5, 0.75, 1), key=lambda v: bacc(y[a], mixed(withfp, v)[a].argmax(1)))
        one[b] = mixed(withfp, lam)[b]
        out[b] = mixed(out, lam)[b]
    report(" / ".join(q.replace("gemini-", "").replace("claude-", "") for q in p)[:37], one.argmax(1), ref2)
report("all specialists together", out.argmax(1), ref2)

print("\nHow much does knowing the prompt group help? (true prompts, 1-4 answers each)")
for seed in range(3):
    r = np.random.default_rng(seed)
    keep = np.concatenate([r.choice(np.flatnonzero(g == p), r.integers(1, 5), replace=False) for p in np.unique(g)])
    z = withfp[keep] - withfp[keep].mean(1, keepdims=True)
    c = z.copy()
    for p in np.unique(g[keep]):
        m = g[keep] == p
        if m.sum() > 1:
            c[m] += 0.15 * (z[m] - z[m].mean(0))
    print(f"  draw {seed}: alone {np.mean(z.argmax(1) == y[keep]):.4f}, with group centring {np.mean(c.argmax(1) == y[keep]):.4f} ({len(keep)} rows)")
