"""Compare classifiers and the style features on the same prompt-grouped folds (official data only)."""
import warnings
import numpy as np, pandas as pd
from scipy.special import log_softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as bacc
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
import baseline as B

warnings.filterwarnings("ignore")
tr = B.load_train(); y = tr["model"].to_numpy(); L = np.array(sorted(B.LABELS)); N_STYLE = 24
models = {"logreg_C10": lambda: LogisticRegression(C=10, max_iter=1000),
          "logreg_C50": lambda: LogisticRegression(C=50, max_iter=1000),
          "svm_C0.5": lambda: LinearSVC(C=0.5)}
runs = [(m, s) for m in models for s in (True, False) if not (m == "logreg_C50" and not s)]
oof = {f"{m}{'+style' if s else ''}": np.zeros((len(tr), 18)) for m, s in runs}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=B.SEED)
fold = np.zeros(len(tr), int)
for k, (a, b) in enumerate(cv.split(tr, y, groups=tr["prompt_id"])):
    fold[b] = k
    f = B.Features(); Xa = f.fit_transform(list(tr.text.iloc[a])); Xb = f.transform(list(tr.text.iloc[b]))
    for m, s in runs:
        cut = slice(None) if s else slice(0, Xa.shape[1] - N_STYLE)
        c = models[m]().fit(Xa[:, cut], y[a]); assert (c.classes_ == L).all()
        oof[f"{m}{'+style' if s else ''}"][b] = log_softmax(c.decision_function(Xb[:, cut]), axis=1)
    print("fold", k, "done", flush=True)
for n, p in oof.items():
    print(f"{n:18s} {bacc(y, L[p.argmax(1)]):.4f}  folds", [round(bacc(y[fold == k], L[p[fold == k].argmax(1)]), 3) for k in range(5)])
best = max(oof, key=lambda n: bacc(y, L[oof[n].argmax(1)])); pred = L[oof[best].argmax(1)]
np.savez_compressed(B.HERE / "reports/oof_train_only.npz", labels=L, fold=fold, id=tr["id"].to_numpy(str), **oof)
lab = lambda m: "gemini" if m.startswith("gem") else m.split("-")[0].rstrip("0123456789.")
print("\nbest:", best, "| right company:", round(np.mean([lab(i) == lab(j) for i, j in zip(y, pred)]), 3))
n = tr.text.str.split().str.len()
print("accuracy by length:", pd.Series(pred == y).groupby(pd.cut(n, [0, 60, 120, 180, 1000])).mean().round(3).to_dict())
cm = pd.crosstab(y, pred); np.fill_diagonal(cm.values, 0) if cm.values.flags.writeable else None
print("\nmost common mix-ups (true -> guessed, of ~150)")
print(pd.crosstab(y, pred).stack().rename("n").reset_index().set_axis(["true", "guess", "n"], axis=1).query("true != guess").nlargest(10, "n").to_string(index=False))
print("\nrecall\n" + pd.Series(pred == y).groupby(y).mean().sort_values().round(3).to_string())
