"""Checks on a tiny random Qwen3.8: JAX = official PyTorch code, the full training run works, and the saved reader
gives the same scores in PyTorch as in JAX. Run on a CPU with XLA_FLAGS=--xla_force_host_platform_device_count=8."""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def tiny_model(folder, layers=8):
    import torch
    from safetensors.torch import save_file
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel
    torch.manual_seed(0)
    c = dict(vocab_size=1024, hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4,
             num_key_value_heads=2, head_dim=32, linear_num_key_heads=2, linear_num_value_heads=6, linear_key_head_dim=16,
             linear_value_head_dim=16, linear_conv_kernel_dim=4, rms_norm_eps=1e-6, attention_bias=False,
             layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(layers)],
             rope_parameters=dict(rope_type="default", rope_theta=10000000, partial_rotary_factor=0.25, mrope_section=[2, 1, 1],
                                  mrope_interleaved=True))
    m = Qwen3_5TextModel(Qwen3_5TextConfig(**c)).float().eval()
    with torch.no_grad():                   # move every weight off its default, so a forgotten one shows
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    os.makedirs(folder, exist_ok=True)
    save_file({"model.language_model." + k: v.contiguous().clone() for k, v in m.state_dict().items()}, f"{folder}/model.safetensors")
    json.dump({"text_config": c}, open(f"{folder}/config.json", "w"))
    return m, c


def tiny_data(folder, seed=0):
    """Answers whose tokens depend on the label, so that training has something to learn."""
    rng = np.random.default_rng(seed)
    toks, off, lab, pr, sp = [], [0], [], [], []
    for p in range(260):
        for _ in range(rng.integers(1, 7)):
            y = int(rng.integers(18))
            t = np.where(rng.random(n := int(rng.integers(8, 60))) < 0.5, 40 + y, rng.integers(100, 1000, n))
            toks.append(t); off.append(off[-1] + n); lab.append(y); pr.append(p)
            sp.append(0 if p < 170 else 1 if p < 200 else 2 if p < 230 else 3)
    os.makedirs(folder, exist_ok=True)
    np.savez(f"{folder}/tokens.npz", tok=np.concatenate(toks).astype(np.int32), off=np.array(off), label=np.array(lab, np.int32),
             weight=np.ones(len(lab), np.float32), prompt=np.array(pr), split=np.array(sp, np.int32))
    json.dump(dict(labels=[str(i) for i in range(18)], header=[5, 6, 7], eos=0, counts={}), open(f"{folder}/data_meta.json", "w"))


def main(work):
    import torch
    import jax, jax.numpy as jnp
    from jax.sharding import Mesh
    import train27 as T
    from infer27 import Reader27
    assert len(jax.devices()) == 8, "set XLA_FLAGS=--xla_force_host_platform_device_count=8"
    m, c = tiny_model(f"{work}/base")
    tiny_data(f"{work}/data")

    # 1. same hidden states as the official code, base model only
    base = T.load_base(f"{work}/base", c, Mesh(np.array(jax.devices()), ("m",)), np.float32)
    ids = np.random.default_rng(1).integers(0, 1024, (2, 192))
    with torch.no_grad():
        ref = m(input_ids=torch.tensor(ids), use_cache=False).last_hidden_state.numpy()
    end = np.array([[0, 5, 63, 64, 130, 191]] * 2)
    _, last = T.forward(c, base, None, jnp.array(ids), jnp.array(end) * 0, jnp.array(end), dtype=jnp.float32)
    got = np.asarray(last[:, :, 0])
    want = np.stack([ref[b][end[b]] for b in range(2)])
    err = np.abs(got - want).max() / np.abs(want).max()
    print(f"TEST 1 hidden states, JAX against official code: largest relative difference {err:.2e}")
    assert err < 1e-3

    # 2. the whole training program, on 8 simulated chips
    r = subprocess.run([sys.executable, f"{HERE}/train27.py", "--smoke", "--base", f"{work}/base", "--data", f"{work}/data",
                        "--out", f"{work}/out", "--tokens", "2048", "--hours", "1"], capture_output=True, text=True)
    print(r.stdout[-6000:]); print(r.stderr[-3000:])
    assert r.returncode == 0 and "DONE" in r.stdout
    res = json.load(open(f"{work}/out/reader27/meta.json"))["results"]
    first, final = res["pool"][0][1], res["pool"][-1][1]
    print(f"TEST 2 training runs; loss {first:.3f} -> {final:.3f}")
    assert final < first - 0.1

    # 3. the saved reader gives the same scores in PyTorch
    data, z = T.Data(f"{work}/data"), np.load(f"{work}/out/eval_final_host.npz")
    reader, P = Reader27(m, f"{work}/out/reader27"), np.zeros((len(data.label), 18))
    C = np.zeros_like(P)
    lsm = lambda x: torch.log_softmax(x, -1).numpy()
    for k in range(2):
        for L, B, cs in data.batches(2, np.random.default_rng(7 + k), [0.25] * 4, [128, 256], 2048, fill=True):
            for (rows, _), (p, q) in zip(cs, reader([[data.ids(i) for i in rows] for rows, _ in cs])):
                P[rows] += lsm(p) / 2
                C[rows] += lsm(q if len(rows) > 1 else p) / 2
    e1, e2 = np.abs(P[z["rows"]] - z["plain"]).max(), np.abs(C[z["rows"]] - z["cent"]).max()
    print(f"TEST 3 saved reader, PyTorch against JAX: largest difference in log-probability {e1:.2e} and {e2:.2e}")
    assert max(e1, e2) < 5e-3 and np.ptp(z["plain"]) > 0.1
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1])
