"""Accuracy of every saved checkpoint of the full-length run."""
import glob
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working")
truth = pd.read_csv(root / "fulltest_truth.csv", dtype={"id": str}).set_index("id")
for f in sorted(glob.glob(str(root / "checkpoints" / "*.parquet"))) + [str(root / "submission.parquet")]:
    p = pd.read_parquet(f).set_index("id").model
    ok = (p.loc[truth.index] == truth.model)
    per = ok.groupby(truth.model).mean()
    fresh = truth.src != "train"
    per_fresh = ok[fresh].groupby(truth.model[fresh]).mean()
    print(f"{Path(f).stem:14s} balanced accuracy {per.mean():.4f}  without training rows {per_fresh.mean():.4f}", flush=True)
