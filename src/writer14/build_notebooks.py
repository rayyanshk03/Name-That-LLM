"""Write the two private Kaggle notebooks: build/writer14_prep.ipynb (CPU) and build/writer14_train.ipynb (TPU v5e-8)."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "build"
spec = importlib.util.spec_from_file_location("b27", HERE.parent / "reader27" / "build_notebooks.py")
b27 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b27)
nb, FIND = b27.nb, b27.FIND
PREP27 = HERE.parent / "reader27" / "prep27.py"


def script(path):
    return "code", f"%%writefile {path.name}\n" + path.read_text()


BASE = '''base = os.path.dirname(find("model.safetensors.index.json", "14b-base"))
'''
nb(OUT / "writer14_prep.ipynb", [
    ("markdown", "# Writer model on Qwen3-14B-Base, part 1: data and tests (CPU)\nCleans the public "
     "[Open Pool](https://www.kaggle.com/datasets/crtproduction/name-that-llm-open-pool), sets hold-out prompts apart, and tests the "
     "TPU trainer on a tiny model. The text format follows the class-tagged writer by chelseathng (CC BY-SA 4.0)."),
    ("code", "!pip install -q -U transformers safetensors 2>&1 | tail -2\n!pip list 2>/dev/null | grep -iE '^(jax|jaxlib|torch|transformers|safetensors|ml.dtypes) '"),
    script(HERE / "writer14.py"), script(PREP27), script(HERE / "prep14.py"), script(HERE / "test14.py"),
    ("code", FIND + '''import subprocess, sys
env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=8", JAX_PLATFORMS="cpu")
test = subprocess.run([sys.executable, "test14.py", "/kaggle/temp/t14"], env=env, capture_output=True, text=True)
print(test.stdout[-11000:]); print(test.stderr[-5000:])'''),
    ("code", BASE + '''print(sorted(os.listdir(base)))
r = subprocess.run([sys.executable, "prep14.py", find("ntl_open_pool.parquet"), find("train.csv", "name-that-llm"), base,
                    "/kaggle/working/data14", find("adapter_c1.json")], capture_output=True, text=True)
print(r.stdout[-9000:]); print(r.stderr[-3000:])
assert r.returncode == 0, "data preparation failed"
assert test.returncode == 0 and "ALL TESTS PASSED" in test.stdout, "tests failed"
print("PREP OK")'''),
])
nb(OUT / "writer14_train.ipynb", [
    ("markdown", "# Writer model on Qwen3-14B-Base, part 2: training (TPU v5e-8)\nNeeds the output of part 1 and the official "
     "Qwen3-14B-Base weights (Apache 2.0). The public writer is only scored for comparison; none of its weights go into ours."),
    ("code", "!pip list 2>/dev/null | grep -iE '^(jax|jaxlib|libtpu|safetensors|ml.dtypes|numpy) '\n!python -c 'import safetensors' || pip install -q safetensors\n!free -g | head -2; df -h /kaggle/working | tail -1"),
    script(HERE / "writer14.py"),
    ("code", FIND + BASE + '''data, public = os.path.dirname(find("tokens.npz", "writer14")), os.path.dirname(find("adapter_c1.json"))
import subprocess, sys, time
start, ok = time.time(), False
for tokens in (16384, 8192, 4096):          # smaller batches if the TPU runs out of memory
    left = 8.2 - (time.time() - start) / 3600
    p = subprocess.Popen([sys.executable, "-u", "writer14.py", "--base", base, "--data", data, "--out", "/kaggle/working", "--public", public,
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
