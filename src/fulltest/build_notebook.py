"""Turn a public pipeline notebook into a private full-length test. Only the data folder changes, not the predictions.

usage: build_notebook.py <kernels/pull json> <out.ipynb> [json whose input list is used] [--limits]
--limits adds the time limits of time_limits.py
"""
import ast
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
LIMITS = "--limits" in sys.argv
sys.argv = [a for a in sys.argv if a != "--limits"]
n = json.load(open(sys.argv[1]))
nb = json.loads(n["blob"]["source"])
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}

OLD = '            Path("/kaggle/input/competitions/name-that-llm"),\n'
NEW = '            Path("/kaggle/temp/fulltest"),\n'
CK = "    os.replace(pending,_ntl_store/(tag+'.ready'))\n"
CK_NEW = ("    import shutil as _sh\n    os.makedirs('/kaggle/working/checkpoints',exist_ok=True)\n"
          "    _sh.copy(pending,'/kaggle/working/checkpoints/'+tag+'.parquet')\n") + CK
paths = saves = 0
cells = []
for c in nb["cells"]:
    s = text(c)
    if c["cell_type"] == "code":
        k = s.count(OLD)
        paths += k
        s = s.replace(OLD, NEW)
        if "%%writefile stage_worker.py" in s:
            assert s.count(CK) == 1
            s = s.replace(CK, CK_NEW)
            saves += 1
        cells.append(code(s))
assert (paths, saves) == (2, 1), (paths, saves)
if LIMITS:
    from time_limits import patch
    cells = [code(s) for s in patch([c["source"] for c in cells])]
first = [code("%%writefile make_test.py\n" + (HERE / "make_test.py").read_text()), code("!python make_test.py"),
         code("%%writefile score_fulltest.py\n" + (HERE / "score.py").read_text())]
nb["cells"] = [{"cell_type": "markdown", "metadata": {}, "source": "Private full-length timing test. Not for submission."}] + first + cells + [code("!python score_fulltest.py")]
if len(sys.argv) > 3:
    k = json.loads(json.load(open(sys.argv[3]))["blob"]["source"])["metadata"]["kaggle"]
    # 25223380: the writer's first upload, no longer available. Its mirror is added by hand; Kaggle allows 50 inputs.
    k["dataSources"] = [d for d in k["dataSources"] if d["sourceId"] != 25223380]
    nb["metadata"]["kaggle"] = k
else:
    nb["metadata"].pop("kaggle", None)  # an empty input list would clear the inputs already attached
for c in nb["cells"]:
    s = c["source"]
    if c["cell_type"] == "code" and not s.startswith("!"):
        body = s.split("\n", 1)[1] if s.startswith("%%writefile") else s
        if not (s.startswith("%%writefile") and ".py" not in s.split("\n", 1)[0]):
            ast.parse(body)
Path(sys.argv[2]).write_text(json.dumps(nb))
print("cells", len(nb["cells"]), "bytes", Path(sys.argv[2]).stat().st_size)
