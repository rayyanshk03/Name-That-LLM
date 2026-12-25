"""Tests for the combined notebook. They prove the code works, not that it scores better.

Usage: python src/test_combined.py build/combined.ipynb
"""
import contextlib
import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

cells = ["".join(c["source"]) for c in json.load(open(sys.argv[1]))["cells"]]
find = lambda mark: next(c for c in cells if mark in c)
body = lambda c: c.split("\n", 1)[1] if c.startswith("%%writefile") else c
SIBLING, EXTRA = body(find("Sibling assignment changes")), body(find("print('Extra revisions:'"))
INFER = body(find("%%writefile infer.py"))
LABELS = sorted(pd.read_csv("data/train.csv").model.unique())
ix = {l: i for i, l in enumerate(LABELS)}


def run_step(step, texts, z, groups):
    """Run one step on given scores. Returns answers before and after, and what it printed."""
    ids = [f"r{i:04d}" for i in range(len(texts))]
    with tempfile.TemporaryDirectory() as tmp:
        out, gfile = f"{tmp}/submission.parquet", f"{tmp}/prompt_groups.npz"
        before = pd.DataFrame({"id": ids, "model": np.array(LABELS)[z.argmax(1)]})
        before.to_parquet(out, index=False)
        if groups is not None:
            np.savez(gfile, ids=np.array(ids, dtype="U"), groups=groups)
        env = dict(FAST_COMMIT=False, OUT=out, labels=LABELS, refined_lp=z, os=os, Path=Path,
                   query_df=pd.DataFrame({"id": ids, "text": texts}), base_predictions=before.copy(),
                   validate_submission=pd.read_parquet)
        said = io.StringIO()
        with contextlib.redirect_stdout(said):
            exec(compile(step.replace("/kaggle/temp/prompt_groups.npz", gfile), "step", "exec"), env)
        after = pd.read_parquet(out)
    assert after.id.tolist() == ids and after.columns.tolist() == ["id", "model"]
    assert "skipped" not in said.getvalue(), said.getvalue()
    return before.model.to_numpy(), after.model.to_numpy(), said.getvalue()


def case(second_best_gap):
    """90 unrelated one-passage prompts, plus two passages on one prompt both called gpt-5.6-sol."""
    rng = np.random.default_rng(0)
    texts = [" ".join(f"w{i}x{rng.integers(1e6)}" for _ in range(12)) for i in range(90)]
    texts += ["glacier melting raises coastal flooding risk near harbour towns",
              "glacier melting raises coastal flooding risk for harbour cities"]
    z = np.full((92, 18), -9.0)
    z[np.arange(90), np.arange(90) % 18] = -0.01
    z[90:, ix["gpt-5.6-sol"]] = -0.7
    z[91, ix["gpt-5.6-terra"]] = -0.7 - second_best_gap
    return texts, z, np.r_[np.arange(90), 90, 90]


def test_steps():
    for name, step in (("sibling", SIBLING), ("extra", EXTRA)):
        texts, z, groups = case(0.05)
        old, new, _ = run_step(step, texts, z, groups)
        assert np.flatnonzero(old != new).tolist() == [91] and new[91] == "gpt-5.6-terra", (name, np.flatnonzero(old != new))
        texts, z, groups = case(2.0)                      # strong evidence: a repeated author must stay
        old, new, _ = run_step(step, texts, z, groups)
        assert (old == new).all(), name
        texts, z, groups = case(0.05)                     # no groups file: nothing changes
        old, new, said = run_step(step, texts, z, None)
        assert (old == new).all(), name
        assert name == "extra" or "WARNING" in said
    print("PASS each step changes only the expected row, keeps strong repeats, and warns without groups")


def test_reader_loop():
    """The moved loop in infer.py: blends after each reader, survives a broken one, matches the final blend."""
    code = INFER[INFER.index("def blend(terms):"):INFER.index("def native_stage(P):")]
    n, rng = 40, np.random.default_rng(1)
    truth = rng.integers(0, 18, n)

    def reader(spec):
        if spec["name"] == "broken":
            raise RuntimeError("no memory")
        z = rng.normal(0, 1, (n, 18))
        z[np.arange(n), truth] += 3
        env["BICL"][spec["name"]] = dict(plain=z, cent=z, multi=np.ones(n, bool), rows=np.ones(n, bool))

    with tempfile.TemporaryDirectory() as tmp:
        args = type("A", (), dict(sk_div=1, sinkhorn=0.3, sinkhorn_target_mix=0.35, save_final_logits="", save_lp="",
                                  out=f"{tmp}/s.parquet", bicl_share=0.7, bicl_twin=0.15, bicl_distinct=0.0, pair_share=0.0))
        specs = [dict(name=k, type="bicl", w=1.0) for k in ("one", "broken", "two")]
        env = dict(np=np, pd=pd, os=os, sys=sys, json=json, time=time, a=args, specs=specs, failed=[], BICL={}, LABELS=LABELS,
                   LP={"core": np.log(np.full((n, 18), 1 / 18))}, RUNNERS={"bicl": reader}, y=np.arange(180) % 18,
                   L2I=ix, test=pd.DataFrame({"id": [f"r{i}" for i in range(n)]}), log=lambda *x: None, gpu_mem=lambda: "",
                   gc=type("G", (), {"collect": staticmethod(lambda: 0)}),
                   torch=type("T", (), {"cuda": type("C", (), {"empty_cache": staticmethod(lambda: 0)})}))
        os.environ["NTL_STORE"] = tmp
        exec(compile(code, "infer_part", "exec"), env)
        del os.environ["NTL_STORE"]
        saved = sorted(p.name for p in Path(tmp).glob("*.ready"))
        assert saved == ["01_reader_00.ready", "01_reader_01.ready", "01_reader_02.ready"], saved
        assert env["failed"] == ["broken"]
        assert pd.read_parquet(f"{tmp}/{saved[-1]}").equals(pd.read_parquet(args.out))
    print("PASS answers are saved after every reader, and a broken reader does not stop the others")


def test_guard():
    """The real guard and worker with small fake stages: clean run, crash, timeout, bad file."""
    guard, worker = find("def guarded("), body(find("%%writefile stage_worker.py"))
    names = re.search(r"enumerate\((\[.*?\]), start=2\)", worker)[1]
    first = '''import os, time
from pathlib import Path
NOTEBOOK_STARTED = float(os.environ["NTL_STARTED"]); FAST_COMMIT = False; OUT = "out.txt"
def validate_submission(p):
    t = Path(p).read_text(); assert t.startswith("ok"), t; return t
def _cpu_answers(): Path(OUT).write_text("ok cpu")
'''
    one = 'base_predictions = 1; Path(OUT).write_text("ok base")'
    runs = {"clean": ("Path(OUT).write_text('ok final')", 30, "ok final", (0, False)),
            "crash": ("raise SystemExit(3)", 30, "ok base", (3, False)),
            "timeout": ("Path(OUT).write_text('half'); time.sleep(60)", 4, "ok base", (None, True)),
            "bad answers": ("Path(OUT).write_text('junk')", 30, "ok base", (1, False))}
    here, env = os.getcwd(), {}
    exec(compile(guard, "guard", "exec"), env)

    def check(p):
        assert Path(p).read_text().startswith("ok")

    for name, (two, limit, want, (code, late)) in runs.items():
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                Path("stage_00.py").write_text(first)
                Path("stage_01.py").write_text(one)
                Path("stage_02.py").write_text(two)
                Path("stage_worker.py").write_text(worker.replace(names, "['stage_01.py', 'stage_02.py']"))
                t = time.monotonic()
                with open(os.devnull, "w") as quiet, contextlib.redirect_stderr(quiet):
                    report = env["guarded"]([sys.executable, "-u", "stage_worker.py"], t, limit, check, "out.txt")
                assert Path("out.txt").read_text() == want and (report["exit"], report["timed_out"]) == (code, late), (name, report)
                assert time.monotonic() - t < limit + 5
            finally:
                os.chdir(here)
    print("PASS the guard keeps the newest valid answers after a clean run, crash, timeout and bad file")


def test_simulated():
    """Both steps on training prompts with made-up scores: checks scale, not real accuracy."""
    train = pd.read_csv("data/train.csv", dtype={"id": str})
    fam = np.array([l.split("-")[0] for l in LABELS])
    for seed in range(3):
        rng = np.random.default_rng(seed)
        q = train.sample(frac=1, random_state=seed)
        q = q[q.groupby("prompt_id").cumcount() < 4].reset_index(drop=True)
        y = q.model.map(ix).to_numpy()
        z = 1.1 * (fam[:, None] == fam[None])[y] + rng.normal(0, 0.75, (len(q), 18))
        z[np.arange(len(q)), y] += 1.5
        z -= np.log(np.exp(z).sum(1, keepdims=True))
        g = np.unique(q.prompt_id, return_inverse=True)[1]
        score = lambda m: round(balanced_accuracy_score(q.model, m), 4)
        for name, step in (("sibling", SIBLING), ("extra", EXTRA)):
            old, new, _ = run_step(step, q.text.tolist(), z, g)
            print(f"  simulated, seed {seed}, {name}: {(old != new).sum()} of {len(q)} changed, balanced accuracy {score(old)} -> {score(new)}")
            assert (old != new).mean() <= 0.026


if __name__ == "__main__":
    for c in cells:
        if c.startswith("%%writefile") and c.split("\n", 1)[0].endswith(".py"):
            compile(body(c), c.split("\n", 1)[0], "exec")
    test_steps(); test_reader_loop(); test_guard(); test_simulated()
    print("ALL PASS")
