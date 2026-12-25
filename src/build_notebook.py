"""Wrap src/baseline.py as notebook/baseline_cpu.ipynb for Kaggle (internet off)."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
intro = """# Name That LLM: CPU baseline
Character and word TF-IDF plus punctuation counts, with a linear classifier.

**Inputs to attach:** the competition data, and (optional, recommended) the dataset `crtproduction/name-that-llm-open-pool`.
**Settings:** no accelerator, internet off. The notebook writes `submission.parquet`."""
cell = lambda kind, src: {"cell_type": kind, "metadata": {}, "source": src.splitlines(True),
                          **({"outputs": [], "execution_count": None} if kind == "code" else {})}
nb = {"cells": [cell("markdown", intro), cell("code", (root / "src/baseline.py").read_text())],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i}"
out = root / "notebook/baseline_cpu.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
