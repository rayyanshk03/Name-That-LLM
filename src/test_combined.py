"""Run the two added steps on training prompts with made-up scores, to prove they execute.

The scores are simulated, so the accuracy change here says nothing about the leaderboard.
Usage: python src/test_combined.py build/combined.ipynb
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

cells = ["".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"]]
steps = [next(c for c in cells if m in c and "FAST_COMMIT" in c)
         for m in ("Sibling assignment changes", "Extra revisions:")]
infer = next(c for c in cells if c.startswith("%%writefile infer.py"))
compile(infer.split("\n", 1)[1], "infer.py", "exec")
assert infer.index("Gte = G_q") < infer.index("prompt_groups.npz") < infer.index("def l24_predict")

train = pd.read_csv("data/train.csv", dtype={"id": str})
labels = sorted(train.model.unique())
fam = np.array([l.split("-")[0] for l in labels])
near = (fam[:, None] == fam[None]).astype(float)


def trial(seed, with_groups):
    rng = np.random.default_rng(seed)
    q = train.groupby("prompt_id", group_keys=False).sample(frac=1, random_state=seed)
    q = q[q.groupby("prompt_id").cumcount() < 4].reset_index(drop=True)
    y = pd.Index(labels).get_indexer(q.model)
    z = 1.1 * near[y] + rng.normal(0, 0.75, (len(q), 18))
    z[np.arange(len(q)), y] += 1.5
    z -= np.log(np.exp(z).sum(1, keepdims=True))
    with tempfile.TemporaryDirectory() as tmp:
        out, groups = f"{tmp}/submission.parquet", f"{tmp}/prompt_groups.npz"
        frame = pd.DataFrame({"id": q.id, "model": np.array(labels)[z.argmax(1)]})
        frame.to_parquet(out, index=False)
        if with_groups:
            np.savez(groups, ids=q.id.to_numpy(dtype="U"), groups=np.unique(q.prompt_id, return_inverse=True)[1])
        env = dict(FAST_COMMIT=False, OUT=out, labels=labels, refined_lp=z, query_df=q[["id", "text"]],
                   base_predictions=frame.copy(), validate_submission=pd.read_parquet, os=os, Path=Path)
        seen = [frame.model.to_numpy()]
        for s in steps:
            exec(compile(s.replace("/kaggle/temp/prompt_groups.npz", groups), "step", "exec"), env)
            seen.append(pd.read_parquet(out).model.to_numpy())
    acc = [float((s == q.model.to_numpy()).mean()) for s in seen]
    return len(q), [int((a != b).sum()) for a, b in zip(seen, seen[1:])], acc


for seed in range(3):
    n, changed, acc = trial(seed, True)
    print("rows", n, "changed", changed, "simulated accuracy", [round(x, 4) for x in acc])
    assert sum(changed) > 0
n, changed, _ = trial(0, False)
print("without the groups file, changed", changed)
assert changed == [0, 0]
print("PASS")
