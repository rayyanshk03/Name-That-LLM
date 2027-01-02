"""Time limits for the 0.797 pipeline, so that its last steps always run on a slow disk.

Measured on 2 January 2027: GLM read 433 GB at about 0.04 GB/s (3.2 h), then Kimi, about 1 TB, was killed half way
and the GPT, ATLAS, Flash, sibling, writer and peer steps never ran. No prediction rule changes here.
"""
LIMITED = '''%%writefile limited_run.py
"""subprocess.run with a time limit that also stops the children of the child, so the GPUs are free again."""
import subprocess

import psutil


def run(cmd, env, seconds):
    process = subprocess.Popen(cmd, env=env)
    try:
        code = process.wait(timeout=max(1, seconds))
    except subprocess.TimeoutExpired:
        family = psutil.Process(process.pid).children(recursive=True) + [psutil.Process(process.pid)]
        for p in family:
            try:
                p.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(family, timeout=30)
        process.wait(timeout=30)
        raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
'''

GLM_OLD = "            subprocess.run(_cmd,env=V1_ENV,check=True)\n"
GLM_NEW = '''            from limited_run import run as _limited_run
            _limited_run(_cmd, V1_ENV, 8*3600 + 48*60 - 4500 - (time.monotonic() - NOTEBOOK_STARTED))
'''

KIMI_OLD = '''    kimi_report = {"status": "disabled"}
    if USE_KIMI:
'''
KIMI_NEW = '''    kimi_report = {"status": "disabled"}
    # Kimi starts only if, at the disk speed GLM had, it ends 75 minutes before the limit.
    _kimi_budget = 8*3600 + 48*60 - 4500 - (time.monotonic() - NOTEBOOK_STARTED)
    try:
        import kimi_plan as _kp
        _kimi_gb = sum(f.stat().st_size for r in _kp.verify_inputs(Path("/kaggle/input"))[0] for f in r.glob("*.safetensors")) / 1e9
        _glm_rate = 433.4 / float(_report["int4_seconds"])
        _kimi_needs = _kimi_gb / (1.5 * _glm_rate)
        print("Kimi plan", dict(gb=round(_kimi_gb), glm_gb_s=round(_glm_rate, 3), needs_s=round(_kimi_needs), budget_s=round(_kimi_budget)), flush=True)
        _kimi_fits = _kimi_needs < _kimi_budget
    except Exception as _e_plan:
        print("Kimi plan unavailable", repr(_e_plan)[:200], flush=True)
        _kimi_fits = False
    if not _kimi_fits:
        print("Kimi left out: it would not finish in time", flush=True)
    os.environ["NTL_KIMI_SECONDS"] = str(max(1, _kimi_budget))
    if USE_KIMI and _kimi_fits:
'''

CALL_OLD = '''            subprocess.run(
                cmd,
                check=True,
                env=dict(
                    os.environ,
                    OMP_NUM_THREADS="1",
'''
CALL_NEW = CALL_OLD.replace("                check=True,\n", '                check=True,\n                timeout=float(os.environ["NTL_KIMI_SECONDS"]),\n')


def patch(cells):
    """cells: list of code sources. Returns the patched list with the helper module first."""
    done = {"ntl_stage_36.py": (GLM_OLD, GLM_NEW), "ntl_stage_42.py": (KIMI_OLD, KIMI_NEW), "kimi_apply.py": (CALL_OLD, CALL_NEW)}
    out = [LIMITED]
    for s in cells:
        name = s.split("\n", 1)[0].removeprefix("%%writefile ").strip()
        if name in done:
            old, new = done.pop(name)
            assert s.count(old) == 1, name
            s = s.replace(old, new)
        out.append(s)
    assert not done, done
    return out
