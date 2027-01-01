"""Write the private Kaggle notebooks: build/reader27_prep.ipynb (CPU), reader27_train.ipynb (TPU v5e-8) and reader27_fresh.ipynb (2 x T4)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build"
FIND = '''import glob, os
def find(name, need=""):
    hits = [f for f in glob.glob("/kaggle/input/**/" + name, recursive=True) if need in f]
    assert hits, f"attach the input that has {name}"
    return sorted(hits, key=len)[0]
'''


def nb(path, cells):
    out = []
    for kind, src in cells:
        c = dict(cell_type=kind, metadata={}, source=src.splitlines(True))
        out.append(c if kind == "markdown" else dict(c, outputs=[], execution_count=None))
    path.write_text(json.dumps(dict(cells=out, metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python"),
                    language_info=dict(name="python")), nbformat=4, nbformat_minor=4)))
    print(path, path.stat().st_size)


def script(name):
    return "code", f"%%writefile {name}\n" + (HERE / name).read_text()


OUT.mkdir(exist_ok=True)
nb(OUT / "reader27_prep.ipynb", [
    ("markdown", "# Group reader on Qwen3.8-27B, part 1: data and tests (CPU)\nCleans the public "
     "[Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool), sets hold-out prompts apart, and tests "
     "the TPU trainer on a tiny model. The recipe follows [Run 6A by Shilbii](https://www.kaggle.com/datasets/tarunnn123/ntl-run6a-final)."),
    ("code", "!pip install -q -U transformers safetensors 2>&1 | tail -2\n!pip list 2>/dev/null | grep -iE '^(jax|jaxlib|torch|transformers|safetensors|ml.dtypes) '"),
    script("train27.py"), script("infer27.py"), script("prep27.py"), script("test27.py"),
    ("code", FIND + '''import subprocess, sys
env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu")
test = subprocess.run([sys.executable, "test27.py", "/kaggle/temp/t27"], env=env, capture_output=True, text=True)
print(test.stdout[-9000:]); print(test.stderr[-4000:])'''),
    ("code", '''base = os.path.dirname(find("model-00018-of-00018.safetensors"))
print(sorted(os.listdir(base)))
r = subprocess.run([sys.executable, "prep27.py", find("ntl_open_pool.parquet"), find("train.csv", "name-that-llm"), base, "/kaggle/working/data27"],
                   capture_output=True, text=True)
print(r.stdout[-9000:]); print(r.stderr[-3000:])
assert r.returncode == 0, "data preparation failed"
assert test.returncode == 0 and "ALL TESTS PASSED" in test.stdout, "tests failed"
print("PREP OK")'''),
])
nb(OUT / "reader27_train.ipynb", [
    ("markdown", "# Group reader on Qwen3.8-27B, part 2: training (TPU v5e-8)\nNeeds the output of part 1 and the "
     "[BF16 weights](https://www.kaggle.com/datasets/david735453/qwen3-8-27b-bf16) (Apache 2.0)."),
    ("code", "!pip list 2>/dev/null | grep -iE '^(jax|jaxlib|libtpu|safetensors|ml.dtypes|numpy) '\n!python -c 'import safetensors' || pip install -q safetensors\n!free -g | head -2; df -h /kaggle/working | tail -1"),
    script("train27.py"),
    ("code", FIND + '''base = os.path.dirname(find("model-00018-of-00018.safetensors"))
data = os.path.dirname(find("tokens.npz"))
import subprocess, sys, time
start, ok = time.time(), False
for tokens in (12288, 8192, 4096):          # smaller batches if the TPU runs out of memory
    left = 8.2 - (time.time() - start) / 3600
    p = subprocess.Popen([sys.executable, "-u", "train27.py", "--base", base, "--data", data, "--out", "/kaggle/working",
                          "--hours", f"{left:.2f}", "--tokens", str(tokens)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail = []
    for line in p.stdout:
        print(line, end="", flush=True)
        tail = (tail + [line])[-400:]
    ok = p.wait() == 0
    if ok or "RESOURCE_EXHAUSTED" not in "".join(tail):
        break
    print("out of memory with", tokens, "tokens per step", flush=True)
assert ok, "training failed, see the log above"'''),
])
nb(OUT / "reader27_fresh.ipynb", [
    ("markdown", "# Group reader on Qwen3.8-27B, part 3: does it add to the four public readers?\nTest on "
     "[fresh passages by Aryan Awasthi](https://www.kaggle.com/datasets/aryanawasthiteykik/ntl-frozen-features) (CC BY-SA 4.0), 2 x T4."),
    ("code", "!pip install -q -U transformers accelerate bitsandbytes 2>&1 | tail -2\n!pip list 2>/dev/null | grep -iE '^(torch|transformers|accelerate|bitsandbytes) '\n!nvidia-smi -L"),
    script("infer27.py"), script("fresh27.py"),
    ("code", FIND + '''import subprocess, sys
folder = lambda *k: os.path.dirname(find(*k))
p = subprocess.Popen([sys.executable, "-u", "fresh27.py", "--base", folder("model-00018-of-00018.safetensors"), "--reader", folder("meta.json", "/reader27/"),
                      "--data", folder("tokens.npz", "data27"), "--bank", folder("new_passages.csv"), "--pool", find("ntl_open_pool.parquet"),
                      "--out", "/kaggle/working"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
assert p.wait() == 0, "test failed, see the log above"'''),
])
nb(OUT / "reader27_fresh_score.ipynb", [
    ("markdown", "# Group reader on Qwen3.8-27B, part 3b: score the saved readings again (CPU)"),
    script("fresh27.py"),
    ("code", FIND + '''import subprocess, sys
r = subprocess.run([sys.executable, "fresh27.py", "--saved", os.path.dirname(find("fresh27_outside.npz")), "--bank", os.path.dirname(find("new_passages.csv")),
                    "--pool", find("ntl_open_pool.parquet"), "--out", "/kaggle/working"], capture_output=True, text=True)
print(r.stdout); print(r.stderr[-3000:])
assert r.returncode == 0'''),
])
