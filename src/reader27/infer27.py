"""PyTorch side of the group reader: used on Kaggle's T4s for scoring, and as the reference in the tests."""
import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


class Reader27:
    """model: a Qwen3.5/3.8 text model (embed_tokens, layers, norm). folder: adapter + heads + meta.json from train27.py."""

    def __init__(self, model, folder):
        self.model, self.meta = model.eval(), json.load(open(f"{folder}/meta.json"))
        self.h = {k: v.float() for k, v in load_file(f"{folder}/heads.safetensors").items()}
        st, scale, self.hooks, self.cap = load_file(f"{folder}/adapter_model.safetensors"), self.meta["lora_alpha"] / self.meta["r"], [], {}
        for key in [k for k in st if k.endswith(".lora_A.weight")]:
            mod = model.get_submodule(key.removesuffix(".lora_A.weight").removeprefix("base_model.model.model.language_model."))
            dev = next(mod.parameters()).device
            a, b = st[key].to(dev).float(), st[key.replace("lora_A", "lora_B")].to(dev).float()
            self.hooks.append(mod.register_forward_hook(lambda m, x, y, a=a, b=b:
                              (y.float() + scale * F.linear(F.linear(x[0].float(), a), b)).to(y.dtype)))
        assert len(self.hooks) * 2 == len(st)
        *mid, last = self.meta["tap_layers"]
        for n in mid:
            self.hooks.append(model.layers[n - 1].register_forward_hook(self._tap(n)))
        self.hooks.append(model.norm.register_forward_hook(self._tap(last)))

    def _tap(self, n):
        def f(mod, x, y):
            h = (y[0] if isinstance(y, tuple) else y).float()
            self.cap[n] = torch.stack([torch.stack([h[b, e], h[b, s:e].mean(0)]) for b, s, e in self.spans]).cpu()
        return f

    @torch.no_grad()
    def __call__(self, clusters):
        """clusters: lists of answers (token ids without <eos>). Returns one (plain, centered) pair of logits per cluster."""
        seqs, self.spans = [], []
        for b, answers in enumerate(clusters):
            ids = list(self.meta["header"])
            for t in answers:
                t = list(t)[: self.meta["max_answer"]]
                self.spans.append((b, len(ids), len(ids) + len(t)))
                ids += t + [self.meta["eos"]]
            seqs.append(ids)
        L = max(map(len, seqs))
        # Padding on the right needs no mask: the model reads left to right, so no answer ever sees it.
        x = torch.tensor([s + [self.meta["eos"]] * (L - len(s)) for s in seqs], device=self.model.embed_tokens.weight.device)
        self.model(input_ids=x, use_cache=False)
        z = torch.cat([self.cap[n] for n in self.meta["tap_layers"]], 1)          # (answers, 2 * depths, D)
        z = F.layer_norm(z, z.shape[-1:], eps=1e-5) * self.h["ln_w"] + self.h["ln_b"]
        z = z.flatten(1) * z.shape[1] ** -0.5
        out, i = [], 0
        for answers in clusters:
            k = len(answers)
            c = z[i:i + k]
            d = (c - c.mean(0)) * (k / max(k - 1, 1)) ** 0.5
            out.append((c @ self.h["plain_w"].T + self.h["plain_b"], d @ self.h["cent_w"].T + self.h["cent_b"]))
            i += k
        return out

    def close(self):
        for h in self.hooks:
            h.remove()
