"""Combine two public Kaggle notebooks (both Apache 2.0, both credited in the README).

Base:  posuto, "ntllm 0781 five bicl maxk6 pair merged"  (five readers and a pair reader)
Added: romantamrazov, "Name That LLM - Who am I 2?"      (two steps for repeated authors, and the idea
       of running the work in a guarded child process that falls back to the last good answers)

What changes compared with the base:
1. Prompt groups are saved, because the added steps do nothing without that file.
2. The two repeated-author steps run after the base's own steps.
3. Valid answers are saved after every reader and every later stage. If the run crashes or reaches
   8 h 30 min, the newest valid answers are submitted. The base alone would end with no score.

Usage: python src/build_combined.py BASE.ipynb DONOR.ipynb OUT.ipynb
"""
import ast
import hashlib
import json
import sys

LIMIT_HOURS = 8.5
GROUPS = "/kaggle/temp/prompt_groups.npz"

SAVE_GROUPS = f'''os.makedirs("/kaggle/temp", exist_ok=True)
np.savez("{GROUPS}", ids=test.id.astype(str).to_numpy(dtype="U"), groups=Gte)
'''

# Goes inside infer.py's reader loop: blend what has been read so far and keep it as a fallback.
SAVE_READER = '''    try:
        if os.environ.get("NTL_STORE"):
            write_pred(decide(bicl_mix(blend(LP))), f"fallback after {spec['name']}")
            _n = specs.index(spec)
            _t = os.path.join(os.environ["NTL_STORE"], "pending")
            import shutil
            shutil.copyfile(a.out, _t)
            os.replace(_t, os.path.join(os.environ["NTL_STORE"], f"01_reader_{_n:02d}.ready"))
    except Exception as _e:
        log("FALLBACK NOT SAVED:", repr(_e))
'''

FALLBACK = '''
def _cpu_answers():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC
    tr = pd.read_csv(Path(DATA) / "train.csv")
    te = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
    tf = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=24000, sublinear_tf=True)
    clf = LinearSVC(C=1, random_state=113).fit(tf.fit_transform(tr.text.fillna("")), tr.model)
    pd.DataFrame({"id": te.id, "model": clf.predict(tf.transform(te.text.fillna("")))}).to_parquet(OUT, index=False)
'''

WORKER = '''"""Runs the notebook's stages in order and keeps every valid set of answers."""
import os
import sys
from pathlib import Path

STORE = Path(os.environ["NTL_STORE"])


def run_stage(name):
    exec(compile(Path(name).read_text(encoding="utf8"), name, "exec"), globals())


def keep(tag):
    pending = STORE / "pending"
    pending.write_bytes(Path(OUT).read_bytes())
    validate_submission(pending)
    os.replace(pending, STORE / (tag + ".ready"))
    print("Saved answers:", tag, round((time.monotonic() - NOTEBOOK_STARTED) / 3600, 2), "h", flush=True)


run_stage("stage_00.py")
_cpu_answers()
keep("00_cpu")
for _i, _name in enumerate(STAGES_HERE, start=2):
    run_stage(_name)
    if not FAST_COMMIT and "base_predictions" in globals():
        keep(f"{_i:02d}_" + _name[:-3])
if FAST_COMMIT:
    keep("99_preview")
'''

GUARD = '''import os, signal, subprocess, sys, tempfile, time
from pathlib import Path


def guarded(cmd, started, limit, check, out, env=None):
    """Run cmd, stop it at the limit, then put the newest valid answers in place."""
    with tempfile.TemporaryDirectory(prefix="ntl_") as store:
        env = dict(os.environ, NTL_STORE=store, NTL_STARTED=repr(started), **(env or {}))
        proc = subprocess.Popen(cmd, start_new_session=True, env=env)
        timed_out = False
        try:
            code = proc.wait(timeout=max(0, started + limit - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out, code = True, None
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # also ends readers left behind by a crash
        except (ProcessLookupError, PermissionError):
            pass
        proc.wait()
        for path in sorted(Path(store).glob("*.ready"), reverse=True):
            try:
                check(path)
            except Exception as exc:
                print("Rejected", path.name, repr(exc)[:200], flush=True)
                continue
            Path(out).write_bytes(path.read_bytes())
            check(out)
            return {"used": path.stem, "exit": code, "timed_out": timed_out}
    raise RuntimeError(f"no valid answers were saved (exit {code}, timed out {timed_out})")
'''

RUN = '''guard_report = guarded([sys.executable, "-u", "stage_worker.py"], NOTEBOOK_STARTED, LIMIT_HOURS * 3600,
                       validate_submission, OUT)
print("Guard report", guard_report, flush=True)
if FAST_COMMIT:  # a check run must finish cleanly, a scored run may use saved answers
    assert guard_report == {"used": "99_preview", "exit": 0, "timed_out": False}, guard_report
result = validate_submission(OUT)
print("Verified rows", len(result))
result.head()
'''


def text(cell):
    return "".join(cell["source"])


def only(cells, mark):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and mark in text(c)]
    assert len(hits) == 1, (mark, hits)
    return hits[0]


def swap(source, old, new):
    assert source.count(old) == 1, (source.count(old), old[:80])
    return source.replace(old, new)


def donor_steps(cells):
    sibling = text(cells[only(cells, "constrained sibling assignment")])
    assert sibling.startswith("%%writefile")
    writer = ast.parse(text(cells[only(cells, 'Path("stage_worker.py").write_text')]))
    worker = next(n.args[0].value for n in ast.walk(writer)
                  if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "write_text")
    start = worker.index("if not FAST_COMMIT:\n    try:")
    end = worker.index("if not FAST_COMMIT: _ntl_checkpoint('09_extra')")
    warn = (f'if not FAST_COMMIT and not Path("{GROUPS}").exists():\n'
            '    print("WARNING: prompt groups are missing, repeated-author steps will do nothing", flush=True)\n')
    return warn + sibling.split("\n", 1)[1], worker[start:end].rstrip() + "\n"


def patch_infer(s):
    s = swap(s, "LP = {}\nif a.prefit_core:", SAVE_GROUPS + "LP = {}\nif a.prefit_core:")
    # The loop moves below the blending functions, so it can blend after each reader.
    start = s.index("for spec in specs:\n    try:\n        RUNNERS")
    end = s.index("def blend(terms):")
    loop, s = s[start:end], s[:start] + s[end:]
    loop = swap(loop, '    log(spec["name"], "done", gpu_mem())\n', '    log(spec["name"], "done", gpu_mem())\n' + SAVE_READER)
    final = "P = pair_mix(bicl_distinct(bicl_family(bicl_mix(blend(LP)))))"
    s = swap(s, final, loop + final)
    # A reader stuck on a slow disk counts as failed after 75 minutes and the others go on.
    s = swap(s, 'TOKENIZERS_PARALLELISM="false")\n    ).returncode\n    if code != 0 or not os.path.exists(out):\n'
                '        raise RuntimeError(f"bicl worker',
             'TOKENIZERS_PARALLELISM="false"),\n        timeout=75 * 60,\n    ).returncode\n'
             '    if code != 0 or not os.path.exists(out):\n        raise RuntimeError(f"bicl worker')
    s = swap(s, 'code = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", '
                'TOKENIZERS_PARALLELISM="false")).returncode\n            if code != 0 or not os.path.exists(out):\n'
                '                raise RuntimeError(f"pair',
             'code = subprocess.run(cmd, env=dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", '
             'TOKENIZERS_PARALLELISM="false"), timeout=75 * 60).returncode\n'
             '            if code != 0 or not os.path.exists(out):\n                raise RuntimeError(f"pair')
    compile(s.split("\n", 1)[1], "infer.py", "exec")
    return s


def patch_reader(s):
    """The public Mistral copy asks for bfloat16, which a T4 only emulates: 64 tokens/s, about 2.7 h on the full test.
    float16 was measured about 6 times faster with the same accuracy (aryanawasthiteykik's public 0.774 notebook)."""
    return swap(s, '    model.eval()\n    log("  bicl base (NF4)"', '''    asked = [m for m in model.modules() if getattr(m, "compute_dtype", None) is torch.bfloat16]
    if "mistral" in type(model).__name__.lower():       # Gemma can overflow in float16, so the others stay as they are
        for m in asked:
            m.compute_dtype, m.compute_type_is_set = torch.float16, True
        log("  bicl float16 fix: changed", len(asked), "layers")
    elif asked:
        log("  bicl note:", len(asked), "layers use bfloat16, left as they are")
    model.eval()
    log("  bicl base (NF4)"''')


def cell(kind, source):
    extra = {"execution_count": None, "outputs": []} if kind == "code" else {}
    return {"cell_type": kind, "metadata": {}, "source": source.splitlines(True), **extra}


def build(base, donor):
    cells = base["cells"]
    i = only(cells, "%%writefile infer.py")
    cells[i]["source"] = patch_infer(text(cells[i])).splitlines(True)
    i = only(cells, "def load_model_4bit")
    cells[i]["source"] = patch_reader(text(cells[i])).splitlines(True)
    sibling, extra = donor_steps(donor["cells"])
    at = only(cells, "def flash_neighbors") + 1
    cells[at:at] = [cell("code", sibling), cell("code", extra)]
    setup, shown = only(cells, "NOTEBOOK_STARTED = time.monotonic()"), only(cells, "from IPython.display import display")

    out, stages = [], []
    for k, c in enumerate(cells):
        s = text(c)
        if c["cell_type"] != "code" or s.startswith("%%writefile"):
            out.append(c)
        elif k == setup:
            out.append(c)
            first = swap(s, "NOTEBOOK_STARTED = time.monotonic()", 'NOTEBOOK_STARTED = float(os.environ["NTL_STARTED"])')
            compile(first + FALLBACK, "stage_00.py", "exec")
            out.append(cell("code", "%%writefile stage_00.py\n" + first + "\n" + FALLBACK))
        elif k < shown:
            name = f"stage_{len(stages) + 1:02d}.py"
            compile(s, name, "exec")
            stages.append(name)
            out.append(cell("code", f"%%writefile {name}\n" + s))
        elif k == shown:
            out.append(cell("markdown", "Run every stage in a child process. Repeated-author steps and the guard idea are from "
                            "[Who am I 2?](https://www.kaggle.com/code/romantamrazov/name-that-llm-who-am-i-2) by romantamrazov."))
            out.append(cell("code", "%%writefile stage_worker.py\n" + WORKER.replace("STAGES_HERE", repr(stages))))
            out.append(cell("code", GUARD))
            out.append(cell("code", RUN.replace("LIMIT_HOURS", str(LIMIT_HOURS))))
        else:
            out.append(c)
    base["cells"] = out
    version = hashlib.sha256("".join(map(text, out)).encode()).hexdigest()[:10]
    out.insert(0, cell("code", f'print("combined v2, build {version}: 5 readers + pair reader + repeated-author steps, '
                               f'stops at {LIMIT_HOURS} h")'))
    return base, version, stages


if __name__ == "__main__":
    nb, version, stages = build(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    json.dump(nb, open(sys.argv[3], "w"))
    print("build", version, "|", len(nb["cells"]), "cells |", len(stages), "stages")
