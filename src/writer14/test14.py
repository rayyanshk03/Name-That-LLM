"""Checks on a tiny random Qwen3: JAX = official PyTorch code, the full run learns, and the saved adapter gives the same
scores in PyTorch the way the public writer stage applies it. CPU, XLA_FLAGS=--xla_force_host_platform_device_count=8."""
import json, os, subprocess, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def tiny_model(folder):
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    m = Qwen3ForCausalLM(Qwen3Config(vocab_size=1024, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                                     num_key_value_heads=2, head_dim=32, rope_theta=1000000.0, tie_word_embeddings=False,
                                     attention_bias=False)).float().eval()
    with torch.no_grad():                   # move every weight off its default, so a forgotten one shows
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    m.save_pretrained(folder)
    return m


def tiny_data(folder, labels, seed=0):
    """Texts whose tokens depend on the label. Same files as prep14.py."""
    rng = np.random.default_rng(seed)
    toks, off, lab, pr, sp = [], [0], [], [], []
    for p in range(400):
        for _ in range(rng.integers(1, 7)):
            y = int(rng.integers(18))
            n = int(rng.integers(10, 50))
            toks.append(np.where(rng.random(n) < 0.5, 40 + y, rng.integers(100, 1000, n)))
            off.append(off[-1] + n); lab.append(y); pr.append(p)
            sp.append(0 if p < 300 else 1 if p < 340 else 2 if p < 370 else 3)
    os.makedirs(folder, exist_ok=True)
    np.savez(f"{folder}/tokens.npz", tok=np.concatenate(toks).astype(np.int32), off=np.array(off), label=np.array(lab, np.int32),
             weight=np.ones(len(lab), np.float32), prompt=np.array(pr), split=np.array(sp, np.int32))
    cfg = dict(prefix="Model: {c}\n", max_text_tokens=40,
               context=dict(first="Other:\n", mark="[{j}] ", end="\n", max_tokens=60, max_mate=20, most=3))
    pieces = dict(tags=[[5, 10 + i, 6] for i in range(18)], first=[7, 8], end=[9], mark=[[30, 31], [30, 32], [30, 33]])
    json.dump(dict(labels=labels, cfg=cfg, pieces=pieces, counts={}), open(f"{folder}/data_meta.json", "w"))


def torch_scores(m, seqs):
    import torch
    out = []
    for head, x in seqs:
        with torch.no_grad():
            z = torch.log_softmax(m(input_ids=torch.tensor([head + x]), use_cache=False).logits[0].float(), -1)
        out.append(float(z[len(head) - 1:-1].gather(-1, torch.tensor(x)[:, None]).double().sum()))
    return np.array(out)


def main(work):
    import torch
    import jax, jax.numpy as jnp
    from jax.sharding import Mesh
    from safetensors.torch import load_file
    import writer14 as W
    from prep27 import LABELS
    assert len(jax.devices()) == 8, "set XLA_FLAGS=--xla_force_host_platform_device_count=8"
    m = tiny_model(f"{work}/base")
    tiny_data(f"{work}/data", LABELS)
    cfg = json.load(open(f"{work}/base/config.json"))
    data = W.Data(f"{work}/data")

    # 1. same text scores as the official code, base model only, with context and padding
    base = W.load_base(f"{work}/base", cfg, Mesh(np.array(jax.devices()).reshape(2, 4), ("d", "m")), np.float32)
    lora = W.init_lora(cfg, base, 16)
    L, per, items = data.plan(np.flatnonzero(data.split == 2)[:12], np.random.default_rng(0), [0.2, 0.3, 0.3, 0.2], 4, [192], 4096)[0]
    b, row = data.batch(L, per, items)
    got = np.asarray(W.text_logp(cfg, base, lora, jnp.array(b["ids"]), jnp.array(b["start"]), jnp.array(b["end"]), dtype=jnp.float32))
    seqs = [(b["ids"][r, :b["start"][r]].tolist(), b["ids"][r, b["start"][r]:b["end"][r]].tolist()) for r in range(4 * len(items))]
    want = torch_scores(m, seqs)
    err = np.abs(got[:len(want)] - want).max()
    print(f"TEST 1 text scores, JAX against official code: largest difference {err:.2e} on values near {np.abs(want).mean():.0f}")
    assert err < 2e-2 and any(c for _, c, _ in items)

    # 2. the whole training program on 8 simulated chips
    r = subprocess.run([sys.executable, f"{HERE}/writer14.py", "--smoke", "--base", f"{work}/base", "--data", f"{work}/data",
                        "--out", f"{work}/out", "--tokens", "2048", "--hours", "1"], capture_output=True, text=True)
    print(r.stdout[-7000:]); print(r.stderr[-3000:])
    assert r.returncode == 0 and "DONE" in r.stdout
    res = json.load(open(f"{work}/out/writer14/results.json"))["results"]
    print("TEST 2 training runs; write loss", res["write"][0][1], "->", res["write"][-1][1], "| tell loss", res["tell"][0][1], "->", res["tell"][-1][1])
    assert res["write"][-1][1] < res["write"][0][1] - 0.05 and res["tell"][-1][1] < res["tell"][0][1]

    # 3. the saved adapter, applied in PyTorch like writer_lm.py does
    sd, ac = load_file(f"{work}/out/writer14/adapter_c1.safetensors"), json.load(open(f"{work}/out/writer14/adapter_c1.json"))
    mods, scale = dict(m.named_modules()), ac["alpha"] / ac["r"]
    names = sorted({k.rsplit(".", 1)[0] for k in sd})
    assert len(names) == 7 * 3
    for n in names:
        A, B = sd[n + ".lora_A"], sd[n + ".lora_B"]
        assert A.shape[1] == mods[n].in_features and B.shape[0] == mods[n].out_features, n
        mods[n].register_forward_hook(lambda mod, args, out, A=A, B=B: out + ((args[0] @ A.t()) @ B.t()) * scale)
    z = np.load(f"{work}/out/writer_final_host.npz")
    at, worst = {int(r): i for i, r in enumerate(z["rows"])}, 0.0
    for L, per, items in data.plan(z["rows"], np.random.default_rng(11), [0.4, 0.3, 0.3], 0, [64, 128, 192], 4096)[:4]:
        for i, ctx, tags in items:
            s = torch_scores(m, [(ctx + data.meta["pieces"]["tags"][t], data.text(i, 40)) for t in tags])
            worst = max(worst, float(np.abs(s - z["s"][at[i]]).max()))
    print(f"TEST 3 saved adapter, PyTorch against JAX: largest difference {worst:.2e}")
    assert worst < 2e-2
    back = W.load_adapter(f"{work}/out/writer14", cfg)
    assert np.array_equal(back["mlp.up_proj.A"][1], sd["model.layers.1.mlp.up_proj.lora_A"].numpy())
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1])
