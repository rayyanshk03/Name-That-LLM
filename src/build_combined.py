"""Combine two public Kaggle notebooks (both Apache 2.0, both credited in the README).

Base:  posuto, "ntllm 0781 five bicl maxk6 pair merged"  (five readers and a pair reader)
Added: romantamrazov, "Name That LLM - Who am I 2?"      (two steps for repeated authors)

The added steps read prompt_groups.npz and do nothing if it is missing. The base notebook
never writes it, so this script also adds the line that saves it.

Usage: python src/build_combined.py BASE.ipynb DONOR.ipynb OUT.ipynb
"""
import ast
import json
import sys

ANCHOR = "LP = {}\nif a.prefit_core:"
SAVE = (
    'os.makedirs("/kaggle/temp", exist_ok=True)\n'
    'np.savez("/kaggle/temp/prompt_groups.npz", ids=test.id.astype(str).to_numpy(dtype="U"), groups=Gte)\n'
)


def text(cell):
    return "".join(cell["source"])


def only(cells, mark):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and mark in text(c)]
    assert len(hits) == 1, (mark, hits)
    return hits[0]


def donor_steps(cells):
    sibling = text(cells[only(cells, "constrained sibling assignment")])
    assert sibling.startswith("%%writefile")
    sibling = sibling.split("\n", 1)[1]
    writer = ast.parse(text(cells[only(cells, 'Path("stage_worker.py").write_text')]))
    worker = next(n.args[0].value for n in ast.walk(writer)
                  if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_text")
    start = worker.index("if not FAST_COMMIT:\n    try:")
    end = worker.index("if not FAST_COMMIT: _ntl_checkpoint('09_extra')")
    return sibling, worker[start:end].rstrip() + "\n"


def code(source):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": source.splitlines(True)}


def main(base_path, donor_path, out_path):
    nb, donor = json.load(open(base_path)), json.load(open(donor_path))
    cells = nb["cells"]
    i = only(cells, ANCHOR)
    source = text(cells[i])
    assert source.startswith("%%writefile infer.py") and source.count(ANCHOR) == 1
    cells[i]["source"] = source.replace(ANCHOR, SAVE + ANCHOR).splitlines(True)
    sibling, extra = donor_steps(donor["cells"])
    for s in (sibling, extra):
        compile(s, "step", "exec")
    at = only(cells, "def flash_neighbors") + 1
    cells[at:at] = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "Repeated-author steps by romantamrazov, from "
            "[Who am I 2?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i-2), settings unchanged."]},
        code(sibling), code(extra)]
    json.dump(nb, open(out_path, "w"))
    print("cells", len(cells), "| groups saved in cell", i, "| steps added at", at + 1, at + 2)


if __name__ == "__main__":
    main(*sys.argv[1:4])
